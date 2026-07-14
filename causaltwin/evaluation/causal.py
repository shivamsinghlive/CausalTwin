"""Causal-validity metrics (the framework's PRIMARY axis for CausalTwin).

References:
  PEHE / eps_ATE   -- Hill (2011); Shalit, Johansson & Sontag (2017).
  ATT              -- Imbens & Rubin (2015).
  Counterfactual nRMSE over horizons -- Bica et al. (2020), CRN protocol.
"""

from __future__ import annotations

import numpy as np


def _flat(a):
    return np.asarray(a, dtype=float).ravel()


def sqrt_pehe(cate_pred, ite_true) -> float:
    """sqrt(PEHE) = sqrt(mean((tau_hat - tau)^2)). Precision in Estimation of
    Heterogeneous Effect (Hill 2011)."""
    p, t = _flat(cate_pred), _flat(ite_true)
    return float(np.sqrt(np.mean((p - t) ** 2)))


def abs_ate_error(cate_pred, ite_true) -> float:
    """eps_ATE = | mean(tau_hat) - mean(tau) |."""
    return float(abs(_flat(cate_pred).mean() - _flat(ite_true).mean()))


def abs_att_error(cate_pred, ite_true, treated_mask) -> float:
    """eps_ATT = | mean(tau_hat | treated) - mean(tau | treated) |."""
    m = _flat(treated_mask).astype(bool)
    p, t = _flat(cate_pred)[m], _flat(ite_true)[m]
    if p.size == 0:
        return float("nan")
    return float(abs(p.mean() - t.mean()))


def counterfactual_nrmse_per_horizon(pred_traj, true_traj, normalizer=None):
    """Normalized RMSE of counterfactual outcomes per projection horizon.

    Args:
        pred_traj, true_traj: (n_samples, horizon) counterfactual outcomes.
        normalizer: scalar to divide RMSE by (default: max|true|, the CRN convention).

    Returns array (horizon,) of nRMSE.
    """
    pred = np.asarray(pred_traj, float)
    true = np.asarray(true_traj, float)
    if normalizer is None:
        normalizer = np.max(np.abs(true)) or 1.0
    rmse = np.sqrt(np.mean((pred - true) ** 2, axis=0))
    return rmse / normalizer


def counterfactual_consistency(pred_factual, observed_factual) -> float:
    """Consistency: under the *observed* treatment, predicted outcome should match
    the factual outcome. Returns RMSE (lower is better)."""
    return float(np.sqrt(np.mean((_flat(pred_factual) - _flat(observed_factual)) ** 2)))
