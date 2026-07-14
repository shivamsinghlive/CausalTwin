"""
Improved longitudinal synthetic generator with *oracle counterfactuals*.

The original ``create_synthetic_data`` had two flaws that made it unusable as a
causal benchmark:

1. The treatment effect was a single constant for every patient
   (``true_ite = causal_effect``), so PEHE / CATE were degenerate (0/0).
2. The "unobserved" confounder U was packed into the observed feature vector, so
   a model could read the very thing it was meant to deconfound.

This generator fixes both. It draws from an explicit structural causal model with
**time-varying confounding** and **heterogeneous, covariate-dependent treatment
effects**, and it can produce exact potential outcomes Y(do(A=a)) for any
intervention because the structural equation for Y is known in closed form.

Structural model (per patient, per timestep t), single- or multi-treatment:

    U_t   = rho * U_{t-1} + sqrt(1-rho^2) * eps^U                  (latent AR(1))
    X_t   = W_xx X_{t-1} + W_xa A_{t-1} + gamma * W_xu U_t + eps^X (covariates)
    A^j_t ~ Bernoulli( sigmoid( w_a . X_t + alpha * (u_scalar_t) ) ) (confounded)
    tau_t = tau0 * (1 + kappa * tanh(W_tx X_t))                     (HETEROGENEOUS)
    Y_t   = w_y . X_t + gamma * (u_scalar_t) + tau_t . A_t + eps^Y  (outcome)

The A->Y effect ``tau_t`` depends on covariates (kappa>0), giving genuine effect
heterogeneity. U enters both A and Y, so it is a *time-varying confounder*; when
``hidden_confounding=True`` its columns are tagged role "u" and withheld from the
model, when ``False`` they are tagged "x" and exposed (sequential ignorability holds).

References for the regime: Robins (1986) g-formula; Bica et al. (2020) Time-Series
Deconfounder; Li et al. (2021) G-Net.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import networkx as nx
import numpy as np
import torch

from ..schema import VariableSchema


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class LongitudinalSCMGenerator:
    """Known longitudinal SCM with closed-form potential outcomes.

    All structural weights are fixed at construction (by ``seed``) so that
    counterfactual rollouts are reproducible and exact.
    """

    n_covariates: int = 5
    n_treatments: int = 1
    n_latent: int = 1
    confounding_strength: float = 1.0  # gamma: U -> Y magnitude (residual confounding)
    propensity_confounding: float = 1.0  # alpha: U -> A magnitude
    proxy_strength: float = 0.3  # U -> X: how well covariates proxy U. Low => strong
    #                              residual hidden confounding (X cannot deconfound).
    effect_base: float = -0.5  # tau0: baseline A->Y effect
    effect_heterogeneity: float = 0.8  # kappa: covariate modulation of tau
    rho: float = 0.7  # latent AR(1) persistence
    noise_x: float = 0.3
    noise_y: float = 0.3
    hidden_confounding: bool = True
    seed: int = 42

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        dx, da, du = self.n_covariates, self.n_treatments, self.n_latent
        # Structural weights (fixed)
        self.W_xx = 0.5 * rng.standard_normal((dx, dx)) / np.sqrt(dx)
        self.W_xa = 0.4 * rng.standard_normal((dx, da))
        self.W_xu = 0.6 * rng.standard_normal((dx, du))
        self.w_a = rng.standard_normal((da, dx)) / np.sqrt(dx)  # propensity per treatment
        self.W_au = rng.standard_normal((da, du))  # U -> A per treatment
        self.w_y = rng.standard_normal(dx) / np.sqrt(dx)  # X -> Y
        self.w_yu = rng.standard_normal(du)  # U -> Y
        self.W_tx = rng.standard_normal((da, dx)) / np.sqrt(dx)  # effect modulation
        self._rng = rng

    # ------------------------------------------------------------------
    def schema(self) -> VariableSchema:
        n_latent = self.n_latent
        if self.hidden_confounding:
            # U withheld from the model (role "u")
            return VariableSchema.from_layout(
                n_covariates=self.n_covariates,
                n_treatments=self.n_treatments,
                n_outcomes=1,
                n_latent=n_latent,
            )
        # U exposed as covariates (role "x"): sequential ignorability holds
        return VariableSchema.from_layout(
            n_covariates=self.n_covariates + n_latent,
            n_treatments=self.n_treatments,
            n_outcomes=1,
            n_latent=0,
        )

    def _tau(self, x_t: np.ndarray) -> np.ndarray:
        """Heterogeneous per-treatment effect at covariate state x_t. (da,)"""
        return self.effect_base * (
            1.0 + self.effect_heterogeneity * np.tanh(self.W_tx @ x_t)
        )

    # ------------------------------------------------------------------
    def sample(self, n_samples: int, n_timesteps: int) -> Dict:
        """Generate a dataset with oracle counterfactual annotations.

        Returns a dict with:
            data:        (n, T, n_features) torch tensor in schema layout
            schema:      VariableSchema
            true_dag:    ground-truth nx.DiGraph over roles (per-slice template)
            y_baseline:  (n, T) outcome component independent of A
            tau:         (n, T, da) per-step heterogeneous effects
            true_ite:    (n, T) ITE of treatment 0 (toggle A^0 0->1)
            true_ate:    scalar mean ITE
            U:           (n, T, du) latent path (oracle; for diagnostics)
        """
        rng = self._rng
        dx, da, du = self.n_covariates, self.n_treatments, self.n_latent
        g, a_alpha = self.confounding_strength, self.propensity_confounding

        X = np.zeros((n_samples, n_timesteps, dx))
        A = np.zeros((n_samples, n_timesteps, da))
        Y = np.zeros((n_samples, n_timesteps, 1))
        U = np.zeros((n_samples, n_timesteps, du))
        y_baseline = np.zeros((n_samples, n_timesteps))
        tau = np.zeros((n_samples, n_timesteps, da))

        for i in range(n_samples):
            u_prev = rng.standard_normal(du)
            x_prev = rng.standard_normal(dx)
            a_prev = np.zeros(da)
            for t in range(n_timesteps):
                # latent confounder AR(1)
                u_t = self.rho * u_prev + np.sqrt(1 - self.rho**2) * rng.standard_normal(du)
                # covariates (U leaks into X only through proxy_strength)
                x_t = (
                    self.W_xx @ x_prev
                    + self.W_xa @ a_prev
                    + self.proxy_strength * (self.W_xu @ u_t)
                    + self.noise_x * rng.standard_normal(dx)
                )
                # confounded treatment assignment
                logits = self.w_a @ x_t + a_alpha * (self.W_au @ u_t)
                a_t = rng.binomial(1, _sigmoid(logits)).astype(float)
                # heterogeneous effect + outcome
                tau_t = self._tau(x_t)
                base_t = self.w_y @ x_t + g * (self.w_yu @ u_t) + self.noise_y * rng.standard_normal()
                y_t = base_t + tau_t @ a_t

                X[i, t] = x_t
                A[i, t] = a_t
                Y[i, t, 0] = y_t
                U[i, t] = u_t
                y_baseline[i, t] = base_t
                tau[i, t] = tau_t

                u_prev, x_prev, a_prev = u_t, x_t, a_t

        # assemble feature vector in schema order [X..., A..., Y..., U...]
        if self.hidden_confounding:
            data_np = np.concatenate([X, A, Y, U], axis=-1)
        else:
            data_np = np.concatenate([X, U, A, Y], axis=-1)

        true_ite = tau[..., 0]  # treatment 0
        return {
            "data": torch.from_numpy(data_np).float(),
            "schema": self.schema(),
            "true_dag": self._template_dag(),
            "y_baseline": y_baseline,
            "tau": tau,
            "true_ite": true_ite,
            "true_ate": float(true_ite.mean()),
            "U": U,
            "generator": self,
        }

    # ------------------------------------------------------------------
    def potential_outcome(self, y_baseline: np.ndarray, tau: np.ndarray, a) -> np.ndarray:
        """Exact Y(do(A=a)) given stored baseline and effects.

        y_baseline: (..., ), tau: (..., da), a: (da,) or (..., da).
        Y(a) = baseline + tau . a   (the outcome SE with A set by intervention).
        """
        a = np.asarray(a, dtype=float)
        if a.ndim == 1:
            return y_baseline + (tau * a).sum(axis=-1)
        return y_baseline + (tau * a).sum(axis=-1)

    def _template_dag(self) -> nx.DiGraph:
        """Per-slice ground-truth DAG over roles (for SHD against discovery).

        Nodes use schema indices. Edges: U->X, U->A, U->Y, X->A, X->Y, A->Y.
        """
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
            for xi in s.x_idx:
                dag.add_edge(ui, xi)
            for ai in s.a_idx:
                dag.add_edge(ui, ai)
            for yi in s.y_idx:
                dag.add_edge(ui, yi)
        return dag


def make_synthetic(
    n_samples: int = 500,
    n_timesteps: int = 12,
    hidden_confounding: bool = True,
    seed: int = 42,
    **kwargs,
) -> Dict:
    """Convenience wrapper: build a generator and sample one dataset."""
    gen = LongitudinalSCMGenerator(
        hidden_confounding=hidden_confounding, seed=seed, **kwargs
    )
    return gen.sample(n_samples=n_samples, n_timesteps=n_timesteps)
