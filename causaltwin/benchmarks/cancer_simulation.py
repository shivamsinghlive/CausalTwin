"""
Pharmacokinetic-pharmacodynamic (PK-PD) tumour-growth simulation.

This is the standard longitudinal causal benchmark used by the Counterfactual
Recurrent Network (Bica et al., ICLR 2020) and the Causal Transformer
(Melnychuk et al., ICML 2022), which both build on the tumour-growth model of
Geng, Paganetti & Grassberger (2017). Unlike a real dataset, the dynamics are a
*known* stochastic recursion, so we can roll the tumour volume forward under any
counterfactual treatment sequence and obtain **exact potential outcomes**. That
is what makes it a causal benchmark: PEHE / ITE error need both Y(A=1) and
Y(A=0) for the same patient, which no observational (e.g. Kaggle) dataset has.

Structural model (per patient i, per day t), single binary treatment
(chemotherapy application):

    growth_i ~ patient-level tumour growth rate        (static heterogeneity)
    s_i      ~ patient-level chemo sensitivity (LATENT confounder)
    V_t      = current tumour volume                    (observed, time-varying)
    p_t      = sigmoid( a0 + a1 * z(V_t) + alpha * s_i )   (confounded propensity)
    A_t      ~ Bernoulli(p_t)                           (treat if likely large/sensitive)
    C_{t+1}  = C_t * exp(-ln2 / half_life) + A_t * dose (chemo concentration)
    V_{t+1}  = ( 1 + growth_i * log(K / V_t)
                   - (beta_c + kappa * s_i) * C_{t+1} ) * V_t + eps       (outcome)
    Y_t      := V_{t+1}                                 (next-day volume)

Treatment at day t is assigned from the *current* volume V_t (a genuine
time-varying confounder) and from the latent sensitivity s_i. The A->Y effect
is heterogeneous because it scales with both V_t and s_i. Because the update is
closed-form given (V_t, C_t, eps), the immediate counterfactual is exact:

    ITE_t = Y_t(do(A_t=1)) - Y_t(do(A_t=0)) = -(beta_c + kappa * s_i) * dose * V_t

which is negative (chemotherapy shrinks the tumour). We align the outcome Y_t to
the treatment step t (Y_t is the resulting next-day volume), matching the
same-step ITE convention of the synthetic generator so the evaluation suite and
``CausalTwin.estimate_cate`` apply unchanged.

When ``hidden_confounding=True`` the sensitivity s_i is tagged role "u" and
withheld from the model, so residual confounding remains after adjusting for the
observed volume; when ``False`` it is exposed as a covariate and sequential
ignorability holds.

References:
  Geng, Paganetti & Grassberger (2017), Sci. Rep. 7:13542 (tumour-growth PK-PD).
  Bica, Alaa, Jordon & van der Schaar (2020), ICLR (Counterfactual Recurrent Net).
  Melnychuk, Frauen & Feuerriegel (2022), ICML (Causal Transformer).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import networkx as nx
import numpy as np
import torch

from ..schema import VariableSchema


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class TumourGrowthGenerator:
    """PK-PD tumour-growth simulator with closed-form potential outcomes.

    Constants follow the Geng et al. (2017) parameterisation used by CRN, scaled
    for a stable daily recursion. All per-patient parameters are drawn at
    ``sample`` time from ``seed`` so counterfactual rollouts are exact.
    """

    carrying_capacity: float = 30.0  # K: tumour volume ceiling
    growth_mean: float = 0.08  # mean per-day Gompertz growth rate
    growth_std: float = 0.02  # patient-level growth heterogeneity
    chemo_kill: float = 0.12  # beta_c: base chemo cell-kill per unit concentration
    sensitivity_kill: float = 0.10  # kappa: extra kill scaling with latent sensitivity
    chemo_dose: float = 1.0  # dose delivered when A=1
    chemo_half_life: float = 1.5  # days; sets concentration decay
    propensity_bias: float = -0.5  # a0: base log-odds of treating
    propensity_volume: float = 1.2  # a1: how strongly volume drives treatment (observed)
    propensity_confounding: float = 1.0  # alpha: how strongly sensitivity drives treatment
    v0_mean: float = 6.0  # mean initial volume
    v0_std: float = 1.5
    noise_v: float = 0.05  # multiplicative-scale outcome noise (fraction of V_t)
    hidden_confounding: bool = True
    # -- optional protected group (causal-fairness experiment) ---------------
    with_group: bool = False  # add a binary protected-group covariate G in {0,1}
    group_effect_gap: float = 0.0  # scales chemo kill for G=1: kill *= (1 + gap).
    #   gap<0 => treatment causally helps group 1 LESS (a real effect disparity).
    group_confound_gap: float = 0.0  # scales volume-driven propensity for G=1:
    #   propensity_volume *= (1 + gap). Makes confounding DIFFER by group so a naive
    #   within-group effect comparison is biased differently per group.
    seed: int = 42

    # ------------------------------------------------------------------
    def schema(self) -> VariableSchema:
        # Observed covariates: volume V_t, plus optional group G, plus sensitivity
        # when it is not hidden. Order matches the assembly in ``sample``.
        n_cov = 1 + (1 if self.with_group else 0) + (0 if self.hidden_confounding else 1)
        n_latent = 1 if self.hidden_confounding else 0
        return VariableSchema.from_layout(
            n_covariates=n_cov, n_treatments=1, n_outcomes=1, n_latent=n_latent
        )

    # ------------------------------------------------------------------
    def sample(self, n_samples: int, n_timesteps: int) -> Dict:
        """Generate a dataset with oracle counterfactual annotations.

        Returns the same dict schema as ``make_synthetic``:
            data (n,T,F) torch, schema, true_dag, y_baseline (n,T),
            tau (n,T,1), true_ite (n,T), true_ate, U (n,T,1), generator.
        """
        rng = np.random.default_rng(self.seed)
        K = self.carrying_capacity
        decay = np.exp(-np.log(2.0) / self.chemo_half_life)

        # per-patient heterogeneity
        growth = np.clip(
            rng.normal(self.growth_mean, self.growth_std, n_samples), 1e-3, None
        )
        sens = rng.normal(0.0, 1.0, n_samples)  # latent chemo sensitivity s_i
        # static protected group (0 unless the fairness experiment is enabled)
        group = (
            rng.binomial(1, 0.5, n_samples).astype(float)
            if self.with_group
            else np.zeros(n_samples)
        )

        V = np.zeros((n_samples, n_timesteps))  # observed current volume at step t
        A = np.zeros((n_samples, n_timesteps))
        Y = np.zeros((n_samples, n_timesteps))  # next-day volume (outcome at step t)
        y_base = np.zeros((n_samples, n_timesteps))  # Y_t under do(A_t=0)
        tau = np.zeros((n_samples, n_timesteps))  # ITE_t (effect of do(A_t=1))

        for i in range(n_samples):
            v_t = max(rng.normal(self.v0_mean, self.v0_std), 1.0)
            c_t = 0.0
            g_i = group[i]
            prop_vol_i = self.propensity_volume * (1.0 + self.group_confound_gap * g_i)
            for t in range(n_timesteps):
                # confounded treatment: driven by observed volume + latent sensitivity;
                # the volume-driven part may be stronger for group 1 (group_confound_gap).
                z_v = (v_t - self.v0_mean) / max(self.v0_std, 1e-6)
                logit = (
                    self.propensity_bias
                    + prop_vol_i * z_v
                    + self.propensity_confounding * sens[i]
                )
                a_t = float(rng.binomial(1, _sigmoid(logit)))

                eps = self.noise_v * v_t * rng.standard_normal()
                # group 1's treatment may be causally less effective (group_effect_gap)
                kill = (self.chemo_kill + self.sensitivity_kill * sens[i]) * (
                    1.0 + self.group_effect_gap * g_i
                )
                grow_term = 1.0 + growth[i] * np.log(K / max(v_t, 1e-3))

                # factual and both counterfactual next volumes share (v_t, c_t, eps)
                def next_v(a):
                    c_next = c_t * decay + a * self.chemo_dose
                    return (grow_term - kill * c_next) * v_t + eps

                v_a1, v_a0 = next_v(1.0), next_v(0.0)
                y_t = v_a1 if a_t == 1.0 else v_a0

                V[i, t] = v_t
                A[i, t] = a_t
                Y[i, t] = y_t
                y_base[i, t] = v_a0
                tau[i, t] = v_a1 - v_a0  # exact immediate ITE (negative)

                # advance factual state
                c_t = c_t * decay + a_t * self.chemo_dose
                v_t = max(y_t, 1e-3)

        # assemble in schema order [X..., (U|X), A, Y]; covariate block is
        # [volume, group?, sensitivity?] to match ``schema``.
        Vc = V[..., None]
        Gc = np.broadcast_to(group[:, None, None], (n_samples, n_timesteps, 1)).copy()
        Sc = np.broadcast_to(sens[:, None, None], (n_samples, n_timesteps, 1)).copy()
        Ac = A[..., None]
        Yc = Y[..., None]
        cov = [Vc] + ([Gc] if self.with_group else [])
        if self.hidden_confounding:
            data_np = np.concatenate(cov + [Ac, Yc, Sc], axis=-1)  # [x..., a, y, u]
        else:
            data_np = np.concatenate(cov + [Sc, Ac, Yc], axis=-1)  # [x..., x, a, y]

        out = {
            "data": torch.from_numpy(data_np).float(),
            "schema": self.schema(),
            "true_dag": self._template_dag(),
            "y_baseline": y_base,
            "tau": tau[..., None],
            "true_ite": tau,
            "true_ate": float(tau.mean()),
            "U": Sc,
            "generator": self,
        }
        if self.with_group:
            g0, g1 = group == 0, group == 1
            out["group"] = group  # (n,) static protected attribute
            out["true_ate_group0"] = float(tau[g0].mean())
            out["true_ate_group1"] = float(tau[g1].mean())
            out["true_disparity"] = out["true_ate_group1"] - out["true_ate_group0"]
        return out

    # ------------------------------------------------------------------
    def _template_dag(self) -> nx.DiGraph:
        """Per-slice ground-truth DAG over schema indices (for SHD vs discovery)."""
        s = self.schema()
        dag = nx.DiGraph()
        dag.add_nodes_from(range(s.n_features))
        u_nodes = s.u_idx if self.hidden_confounding else []
        for xi in s.x_idx:
            for yi in s.y_idx:
                dag.add_edge(xi, yi)
            for ai in s.a_idx:
                dag.add_edge(xi, ai)
        for ai in s.a_idx:
            for yi in s.y_idx:
                dag.add_edge(ai, yi)
        for ui in u_nodes:
            for ai in s.a_idx:
                dag.add_edge(ui, ai)
            for yi in s.y_idx:
                dag.add_edge(ui, yi)
        return dag


def make_cancer_sim(
    n_samples: int = 500,
    n_timesteps: int = 12,
    hidden_confounding: bool = True,
    seed: int = 42,
    **kwargs,
) -> Dict:
    """Convenience wrapper: build a tumour-growth generator and sample a dataset."""
    gen = TumourGrowthGenerator(
        hidden_confounding=hidden_confounding, seed=seed, **kwargs
    )
    return gen.sample(n_samples=n_samples, n_timesteps=n_timesteps)
