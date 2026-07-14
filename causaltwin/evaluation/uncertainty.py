"""Uncertainty-quantification metrics (PRIMARY causal axis).

References:
  CRPS   -- Gneiting & Raftery (2007). Closed form for a Gaussian forecast.
  PICP   -- Prediction Interval Coverage Probability (Khosravi et al. 2011).
  NLL    -- Gaussian negative log-likelihood.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _flat(a):
    return np.asarray(a, float).ravel()


def gaussian_nll(y_true, mu, sigma) -> float:
    y, m, s = _flat(y_true), _flat(mu), np.clip(_flat(sigma), 1e-6, None)
    return float(np.mean(0.5 * np.log(2 * np.pi * s**2) + 0.5 * ((y - m) / s) ** 2))


def crps_gaussian(y_true, mu, sigma) -> float:
    """Closed-form CRPS for a Gaussian predictive distribution (Gneiting 2007)."""
    y, m, s = _flat(y_true), _flat(mu), np.clip(_flat(sigma), 1e-6, None)
    z = (y - m) / s
    crps = s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    return float(np.mean(crps))


def crps_ensemble(y_true, samples) -> float:
    """Sample-based CRPS estimator. samples: (n_points, n_samples)."""
    y = _flat(y_true)
    s = np.asarray(samples, float)
    term1 = np.mean(np.abs(s - y[:, None]), axis=1)
    # E|X - X'| via sorted-sample formula
    term2 = np.array([np.mean(np.abs(row[:, None] - row[None, :])) for row in s])
    return float(np.mean(term1 - 0.5 * term2))


def picp(y_true, lower, upper) -> float:
    """Fraction of true values inside [lower, upper]."""
    y, lo, up = _flat(y_true), _flat(lower), _flat(upper)
    return float(np.mean((y >= lo) & (y <= up)))


def interval_coverage(y_true, mu, sigma, confidence=0.95):
    """Coverage and calibration error of a symmetric Gaussian interval."""
    z = norm.ppf((1 + confidence) / 2)
    s = np.clip(_flat(sigma), 1e-6, None)
    lo, up = _flat(mu) - z * s, _flat(mu) + z * s
    cov = picp(y_true, lo, up)
    return {"coverage": cov, "target": confidence, "calibration_error": abs(cov - confidence)}
