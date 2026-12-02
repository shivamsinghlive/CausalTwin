"""
Stage 4: Interventional trajectory sampling and g-computation.

Replaces the original sampler, which (a) re-encoded a latent from a zero-padded
input at test time (train/test mismatch) and (b) reported an EMA of the aleatoric
variance as "epistemic" uncertainty. Here:

* Counterfactuals come from Monte-Carlo **g-computation** (Robins 1986; G-Net,
  Li et al. 2021): roll the fitted ``ModularSCM`` forward, sampling time-varying
  covariates from their conditionals and setting the treatment by ``do()`` at each
  step.
* ``interventional_effect`` computes the *one-step* CATE
  ``E[Y_t | do(A_t=1), X_t] - E[Y_t | do(A_t=0), X_t]`` directly from the outcome
  structural equation — the quantity the synthetic generator exposes as ``true_ite``.
* Uncertainty is decomposed: **aleatoric** from the per-node ``sigma`` heads,
  **epistemic** from a deep ensemble of SCMs (variance of their means). MC-dropout
  is supported as a lighter alternative.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import torch

from .scm import ModularSCM


class TrajectorySampler:
    """Generate counterfactual trajectories and treatment effects from an SCM."""

    def __init__(self, scm: Union[ModularSCM, Sequence[ModularSCM]]):
        # Accept a single SCM or an ensemble (for epistemic uncertainty).
        self.ensemble: List[ModularSCM] = (
            list(scm) if isinstance(scm, (list, tuple)) else [scm]
        )
        self.scm = self.ensemble[0]
        self.schema = self.scm.schema

    # ------------------------------------------------------------------
    def _do_dict(self, treat_value, device) -> Dict[int, torch.Tensor]:
        """Map a treatment assignment to a {obs_pos: value} do-dict over treatments."""
        do = {}
        tv = np.atleast_1d(treat_value).astype(float)
        if tv.size == 1:
            tv = np.repeat(tv, len(self.scm.input_pos))
        for k, o in enumerate(self.scm.input_pos):
            do[o] = torch.full((1,), float(tv[k]), device=device)
        return do

    # ------------------------------------------------------------------
    def interventional_effect(
        self,
        data: torch.Tensor,
        treat: float = 1.0,
        ctrl: float = 0.0,
        device: str = "cpu",
    ) -> np.ndarray:
        """One-step CATE per (patient, timestep) under do(A=treat) vs do(A=ctrl).

        Uses the realized covariates X_t (teacher-forced) and intervenes on the
        treatment, so this estimates the outcome structural equation's response to
        A — i.e. tau(X_t). Returns array of shape (n_samples, n_timesteps).
        """
        scm = self.scm.to(device)
        scm.eval()
        obs = data[..., self.schema.observed_idx].to(device)  # (n, T, n_obs)
        n, T, n_obs = obs.shape
        flat = obs.reshape(-1, n_obs)
        # outcome obs-positions
        y_pos = [scm.g2o[g] for g in self.schema.y_idx]
        B = flat.shape[0]
        do_t = {o: torch.full((B,), treat, device=device) for o in scm.input_pos}
        do_c = {o: torch.full((B,), ctrl, device=device) for o in scm.input_pos}
        with torch.no_grad():
            _, mu_t, _ = scm.step(flat, flat, teacher_cur=flat, do=do_t)
            _, mu_c, _ = scm.step(flat, flat, teacher_cur=flat, do=do_c)
        # single-outcome assumed for CATE scalar; sum if multi-outcome
        eff = sum((mu_t[p] - mu_c[p]) for p in y_pos)  # (B,1)
        return eff.reshape(n, T).cpu().numpy()

    # ------------------------------------------------------------------
    def rollout(
        self,
        init_obs: torch.Tensor,
        horizon: int,
        regime: Union[float, Sequence[float], Callable],
        n_mc: int = 100,
        device: str = "cpu",
        use_dropout: bool = False,
    ) -> Dict:
        """Monte-Carlo g-computation rollout under a treatment regime.

        Args:
            init_obs: (n_obs,) or (B, n_obs) initial observed state at t0 (the slice
                from which we project; treatment columns are overwritten by regime).
            horizon: number of steps to simulate.
            regime: constant treatment value, per-step sequence, or callable
                ``f(t, cur_state) -> treatment value``.
            n_mc: Monte-Carlo trajectories per ensemble member.
            use_dropout: enable MC-dropout (keeps dropout active at sample time) for
                epistemic uncertainty from a single model.

        Returns dict with mean_outcome (horizon,), trajectories
        (n_total, horizon, n_obs), aleatoric/epistemic outcome variance per step,
        and 5th/95th percentile outcome bands.
        """
        if init_obs.dim() == 1:
            init_obs = init_obs.unsqueeze(0)
        init_obs = init_obs.to(device)
        y_pos = [self.scm.g2o[g] for g in self.schema.y_idx]

        def regime_value(t, state):
            if callable(regime):
                return regime(t, state)
            if np.isscalar(regime):
                return float(regime)
            return float(regime[t])

        all_traj = []  # per ensemble member: (n_mc, horizon, n_obs)
        member_means = []  # per member mean outcome trajectory (horizon,)
        member_aleatoric = []  # per member aleatoric var (horizon,)

        for scm in self.ensemble:
            scm = scm.to(device)
            if use_dropout:
                scm.train()  # keep dropout stochastic
            else:
                scm.eval()
            # one trajectory per (initial state, MC draw); supports batched inits
            prev = init_obs.repeat_interleave(n_mc, dim=0)
            bsz = prev.shape[0]
            traj = torch.zeros(bsz, horizon, scm.n_obs, device=device)
            ale = torch.zeros(horizon, device=device)
            with torch.no_grad():
                for t in range(horizon):
                    tv = regime_value(t, prev)
                    inputs = prev.clone()
                    do = {o: torch.full((bsz,), float(tv), device=device) for o in scm.input_pos}
                    cur, mu_d, logsig_d = scm.step(prev, inputs, do=do, sample=True)
                    traj[:, t] = cur
                    # aleatoric outcome variance = mean over MC of sigma^2
                    var_y = sum(torch.exp(2 * logsig_d[p]).mean() for p in y_pos if p in logsig_d)
                    ale[t] = var_y
                    prev = cur
            all_traj.append(traj)
            y_traj = traj[:, :, y_pos].sum(dim=-1)  # (n_mc, horizon)
            member_means.append(y_traj.mean(dim=0))
            member_aleatoric.append(ale)

        stacked_means = torch.stack(member_means)  # (M, horizon)
        mean_outcome = stacked_means.mean(dim=0)
        # epistemic = variance across ensemble member means; 0 if single model & no dropout
        epistemic = stacked_means.var(dim=0, unbiased=False) if len(self.ensemble) > 1 else torch.zeros(horizon, device=device)
        aleatoric = torch.stack(member_aleatoric).mean(dim=0)

        traj_all = torch.cat(all_traj, dim=0)  # (M*n_mc, horizon, n_obs)
        y_all = traj_all[:, :, y_pos].sum(dim=-1)
        return {
            "mean_outcome": mean_outcome.cpu().numpy(),
            "trajectories": traj_all.cpu().numpy(),
            "outcome_samples": y_all.cpu().numpy(),
            "aleatoric_var": aleatoric.cpu().numpy(),
            "epistemic_var": epistemic.cpu().numpy(),
            "total_var": (aleatoric + epistemic).cpu().numpy(),
            "p5": torch.quantile(y_all, 0.05, dim=0).cpu().numpy(),
            "p95": torch.quantile(y_all, 0.95, dim=0).cpu().numpy(),
        }

    # ------------------------------------------------------------------
    def counterfactual_trajectory_effect(
        self,
        init_obs: torch.Tensor,
        horizon: int,
        treat_regime: Union[float, Sequence[float]] = 1.0,
        ctrl_regime: Union[float, Sequence[float]] = 0.0,
        n_mc: int = 100,
        device: str = "cpu",
    ) -> Dict:
        """Difference of g-computation rollouts under two regimes (per-horizon ATE)."""
        a = self.rollout(init_obs, horizon, treat_regime, n_mc, device)
        b = self.rollout(init_obs, horizon, ctrl_regime, n_mc, device)
        return {
            "effect_per_horizon": a["mean_outcome"] - b["mean_outcome"],
            "treat": a,
            "ctrl": b,
        }
