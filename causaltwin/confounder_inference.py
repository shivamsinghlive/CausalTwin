"""
Stage 2 (optional): Time-Series Deconfounder.

The original module was a plain autoencoder that encoded (X, A, Y) -> Z and
reconstructed *everything including Y*. That leaks the outcome into the latent and
is not a valid deconfounder.

This is a corrected, compact implementation of the Time-Series Deconfounder
(Bica, Alaa & van der Schaar, ICML 2020). The recurrent factor model infers a
per-timestep latent ``Z_t`` from the *history of assigned causes* (treatments) and
observed covariates such that the multiple treatments at time t are **conditionally
independent given (Z_t, history)**. Critically it is trained on the *treatment*
likelihood only — **never** on Y — so ``Z_t`` is a valid substitute confounder, not
an outcome proxy.

Use: fit the factor model, then ``augment`` the dataset by appending ``Z_hat`` as
extra covariate columns; fit ``CausalTwin`` on the augmented data so g-computation
conditions on the substitute confounder.

IDENTIFIABILITY NOTE: the deconfounder addresses *multi-cause* hidden confounding
and assumes >1 treatment per timestep (D'Amour 2019 critique). With a single
treatment its guarantee does not hold; the module warns in that case.
"""

from __future__ import annotations

import warnings
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .schema import VariableSchema


class TimeSeriesDeconfounder(nn.Module):
    """Recurrent factor model over treatment assignments (no outcome leakage)."""

    def __init__(self, dim_a: int, dim_x: int, latent_dim: int = 4, hidden_dim: int = 32):
        super().__init__()
        if dim_a < 2:
            warnings.warn(
                "TimeSeriesDeconfounder assumes multiple causes (dim_a >= 2); "
                "with a single treatment the substitute-confounder guarantee does not hold.",
                stacklevel=2,
            )
        self.dim_a, self.dim_x, self.latent_dim = dim_a, dim_x, latent_dim
        # history encoder over [A_{t-1}, X_{t-1}]
        self.rnn = nn.GRU(dim_a + dim_x, hidden_dim, batch_first=True)
        self.to_post = nn.Linear(hidden_dim, latent_dim * 2)  # q(z_t | h_t): mu, logvar
        # factorized treatment likelihood p(A^j_t | z_t, h_t)
        self.treat_head = nn.Sequential(
            nn.Linear(latent_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim_a),
        )

    def forward(self, a_hist: torch.Tensor, x_hist: torch.Tensor):
        # a_hist, x_hist: (B, T, dim) lagged inputs aligned so output predicts A_t
        h, _ = self.rnn(torch.cat([a_hist, x_hist], dim=-1))  # (B, T, hidden)
        mu, logvar = self.to_post(h).chunk(2, dim=-1)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        logits = self.treat_head(torch.cat([z, h], dim=-1))  # (B, T, dim_a)
        return logits, mu, logvar, z

    # ------------------------------------------------------------------
    def fit(
        self,
        data: torch.Tensor,
        schema: VariableSchema,
        epochs: int = 100,
        lr: float = 1e-3,
        beta: float = 1.0,
        device: str = "cpu",
        verbose: bool = True,
    ) -> "TimeSeriesDeconfounder":
        self.to(device)
        if isinstance(data, np.ndarray):
            data = torch.from_numpy(data).float()
        data = data.to(device)
        A = data[..., schema.a_idx]  # (n, T, dim_a)
        X = data[..., schema.x_idx]  # (n, T, dim_x)
        # lagged history: predict A_t from (A_{t-1}, X_{t-1}); pad first step with zeros
        a_hist = torch.cat([torch.zeros_like(A[:, :1]), A[:, :-1]], dim=1)
        x_hist = torch.cat([torch.zeros_like(X[:, :1]), X[:, :-1]], dim=1)
        opt = optim.Adam(self.parameters(), lr=lr)
        bce = nn.BCEWithLogitsLoss(reduction="mean")
        self.train()
        for epoch in range(epochs):
            logits, mu, logvar, _ = self(a_hist, x_hist)
            recon = bce(logits, A)  # treatment likelihood ONLY (no Y)
            kl = -0.5 * torch.mean(1 + logvar - mu**2 - torch.exp(logvar))
            loss = recon + beta * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            if verbose and (epoch + 1) % max(1, epochs // 10) == 0:
                print(f"  Deconfounder epoch {epoch+1}/{epochs}: loss={float(loss):.4f}")
        return self

    # ------------------------------------------------------------------
    @torch.no_grad()
    def infer_z(self, data: torch.Tensor, schema: VariableSchema) -> np.ndarray:
        """Posterior-mean substitute confounder Z_hat of shape (n, T, latent_dim)."""
        if isinstance(data, np.ndarray):
            data = torch.from_numpy(data).float()
        A = data[..., schema.a_idx]
        X = data[..., schema.x_idx]
        a_hist = torch.cat([torch.zeros_like(A[:, :1]), A[:, :-1]], dim=1)
        x_hist = torch.cat([torch.zeros_like(X[:, :1]), X[:, :-1]], dim=1)
        h, _ = self.rnn(torch.cat([a_hist, x_hist], dim=-1))
        mu, _ = self.to_post(h).chunk(2, dim=-1)
        return mu.cpu().numpy()

    def augment(self, data: torch.Tensor, schema: VariableSchema) -> Tuple[torch.Tensor, VariableSchema]:
        """Append Z_hat as extra covariate columns; return (new_data, new_schema).

        New layout keeps observed columns then inserts the substitute confounders
        as covariates BEFORE treatments/outcome so they are valid parents.
        """
        if isinstance(data, np.ndarray):
            data = torch.from_numpy(data).float()
        z = torch.from_numpy(self.infer_z(data, schema)).float()  # (n,T,L)
        # Rebuild as [X..., Zhat..., A..., Y...] (drop latent u columns entirely)
        X = data[..., schema.x_idx]
        Aa = data[..., schema.a_idx]
        Yy = data[..., schema.y_idx]
        new_data = torch.cat([X, z, Aa, Yy], dim=-1)
        new_schema = VariableSchema.from_layout(
            n_covariates=schema.dim_x + self.latent_dim,
            n_treatments=schema.dim_a,
            n_outcomes=schema.dim_y,
            n_latent=0,
        )
        return new_data, new_schema
