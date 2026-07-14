"""Tests for the unified evaluation suite and the deconfounder integration."""

import numpy as np

from causaltwin import evaluation as ev
from causaltwin.evaluation import causal, generative, trajectory, uncertainty


def test_pehe_and_ate_zero_on_perfect_prediction():
    ite = np.random.RandomState(0).randn(100)
    assert causal.sqrt_pehe(ite, ite) < 1e-9
    assert causal.abs_ate_error(ite, ite) < 1e-9


def test_dtw_identical_is_zero_and_symmetric():
    a = np.array([1.0, 2.0, 3.0, 2.0])
    b = np.array([1.0, 2.0, 3.0, 2.0])
    assert trajectory.dtw_distance(a, b) == 0.0
    c = np.array([1.0, 3.0, 2.0])
    assert abs(trajectory.dtw_distance(a, c) - trajectory.dtw_distance(c, a)) < 1e-9


def test_crps_and_coverage_reasonable():
    rng = np.random.RandomState(0)
    y = rng.randn(20000)
    # closed-form CRPS must agree with the sample-based estimator for the same
    # Gaussian forecast (the joint correctness check).
    crps_cf = uncertainty.crps_gaussian(y, np.zeros_like(y), np.ones_like(y))
    samples = rng.randn(20000, 400)
    crps_mc = uncertainty.crps_ensemble(y, samples)
    assert abs(crps_cf - crps_mc) < 0.02
    # ideal N(0,1) forecast: E[CRPS] ~ 1/sqrt(pi) ~ 0.564
    assert abs(crps_cf - 1 / np.sqrt(np.pi)) < 0.02
    cov = uncertainty.interval_coverage(y, np.zeros_like(y), np.ones_like(y), 0.95)
    assert abs(cov["coverage"] - 0.95) < 0.03


def test_mmd_smaller_for_same_distribution():
    rng = np.random.RandomState(0)
    A = rng.randn(500, 4)
    B = rng.randn(500, 4)
    C = rng.randn(500, 4) + 3.0
    assert generative.mmd_rbf(A, B) < generative.mmd_rbf(A, C)


def test_membership_inference_near_half_when_private():
    rng = np.random.RandomState(0)
    train = rng.randn(300, 5)
    holdout = rng.randn(300, 5)
    synth = rng.randn(300, 5)  # independent => no leakage
    auc = generative.membership_inference_auc(train, holdout, synth)["mia_auc"]
    assert 0.4 < auc < 0.6


def test_deconfounder_runs_and_augments():
    from causaltwin.benchmarks import make_synthetic
    from causaltwin.confounder_inference import TimeSeriesDeconfounder

    d = make_synthetic(n_samples=120, n_timesteps=8, n_treatments=2, hidden_confounding=True, seed=0)
    s = d["schema"]
    dec = TimeSeriesDeconfounder(dim_a=s.dim_a, dim_x=s.dim_x, latent_dim=3)
    dec.fit(d["data"], s, epochs=20, verbose=False)
    z = dec.infer_z(d["data"], s)
    assert z.shape == (120, 8, 3) and np.isfinite(z).all()
    aug, aug_schema = dec.augment(d["data"], s)
    # substitute confounders added as covariates, latent u dropped
    assert aug_schema.dim_x == s.dim_x + 3 and aug_schema.dim_u == 0
