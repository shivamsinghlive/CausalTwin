"""
IHDP semi-synthetic benchmark loader (Hill 2011; Shalit et al. 2017 splits).

IHDP pairs *real* infant-health covariates with *simulated* outcomes, so the true
potential outcomes (and hence the true individual effect) are known while the
covariates are genuine. This lets us measure PEHE / ATE error on real-covariate
data. IHDP is cross-sectional, so we present it as a single time slice with the
standard causal structure covariates -> treatment -> outcome (no temporal edges);
the treatment-effect machinery is exercised, the trajectory machinery is not.

Expects the standard files ``ihdp_npci_1-100.{train,test}.npz`` with arrays
x (n, 25, R), t (n, R), yf (n, R), ycf (n, R), mu0 (n, R), mu1 (n, R).
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from ..schema import VariableSchema


def _adjacency(n_covariates: int):
    """Cross-sectional structure: X->A, X->Y, A->Y; no temporal (inter) edges."""
    F = n_covariates + 2
    intra = np.zeros((F, F), dtype=int)
    inter = np.zeros((F, F), dtype=int)
    a_idx, y_idx = n_covariates, n_covariates + 1
    for i in range(n_covariates):
        intra[i, a_idx] = 1  # covariate -> treatment (confounding)
        intra[i, y_idx] = 1  # covariate -> outcome
    intra[a_idx, y_idx] = 1  # treatment -> outcome
    return intra, inter


def load_ihdp(path: str, replication: int = 0) -> Dict:
    """Load one IHDP replication into CausalTwin's format.

    Returns a dict mirroring the simulator loaders: data (n, T=1, F) tensor in
    schema layout [X..., A, Y], schema, true_ite (n,), true_ate, and the known
    intra/inter adjacency for this cross-sectional graph.
    """
    d = np.load(path)
    x = d["x"][:, :, replication]          # (n, 25)
    t = d["t"][:, replication]             # (n,)
    yf = d["yf"][:, replication]           # factual outcome
    ite = d["mu1"][:, replication] - d["mu0"][:, replication]  # true individual effect
    n, dx = x.shape

    feat = np.concatenate([x, t[:, None], yf[:, None]], axis=1).astype(np.float32)  # (n, F)
    data = feat[:, None, :]                # (n, 1, F): single time slice
    schema = VariableSchema.from_layout(
        n_covariates=dx, n_treatments=1, n_outcomes=1, n_latent=0
    )
    intra, inter = _adjacency(dx)
    return {
        "data": torch.from_numpy(data).float(),
        "schema": schema,
        "true_ite": ite.astype(np.float32),
        "true_ate": float(ite.mean()),
        "intra_adj": intra,
        "inter_adj": inter,
        "n_replications": d["x"].shape[2],
    }
