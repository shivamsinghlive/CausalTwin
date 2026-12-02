"""
Correctness gates for the PK-PD tumour-growth benchmark (CRN / Causal Transformer
family). These pin the oracle-counterfactual contract so the benchmark cannot
silently degenerate the way the original v0.1 synthetic data did.
"""

import numpy as np
import torch

from causaltwin import CausalTwin
from causaltwin.benchmarks import make_cancer_sim, TumourGrowthGenerator


def test_shapes_and_schema():
    d = make_cancer_sim(n_samples=64, n_timesteps=10, hidden_confounding=True, seed=0)
    s = d["schema"]
    assert d["data"].shape == (64, 10, s.n_features)
    # hidden mode: one covariate (volume), one treatment, one outcome, one latent
    assert s.dim_x == 1 and s.dim_a == 1 and s.dim_y == 1 and s.dim_u == 1
    assert d["true_ite"].shape == (64, 10)


def test_effects_are_heterogeneous_and_negative():
    """Chemo shrinks the tumour (ITE < 0) and the effect varies across patients."""
    d = make_cancer_sim(n_samples=300, n_timesteps=8, seed=1)
    ite = d["true_ite"]
    assert ite.mean() < 0  # treatment reduces volume
    assert ite.std() > 1e-3  # genuinely heterogeneous, not a constant


def test_oracle_counterfactual_matches_closed_form():
    """ITE_t == -(beta_c + kappa*s_i) * dose * V_t, exactly, from stored state."""
    gen = TumourGrowthGenerator(hidden_confounding=True, seed=7)
    d = gen.sample(n_samples=50, n_timesteps=6)
    s = d["schema"]
    V = d["data"].numpy()[..., s.x_idx[0]]
    sens = d["U"][..., 0]
    kill = gen.chemo_kill + gen.sensitivity_kill * sens
    expected = -kill * gen.chemo_dose * V
    assert np.allclose(d["true_ite"], expected, atol=1e-6)


def test_hidden_flag_toggles_latent_exposure():
    dh = make_cancer_sim(n_samples=10, n_timesteps=5, hidden_confounding=True, seed=0)
    do = make_cancer_sim(n_samples=10, n_timesteps=5, hidden_confounding=False, seed=0)
    assert dh["schema"].dim_u == 1  # withheld
    assert do["schema"].dim_u == 0 and do["schema"].dim_x == 2  # exposed as covariate


def test_gcomputation_recovers_ate_under_ignorability():
    """With the confounder observed, g-computation should approach the true ATE."""
    d = make_cancer_sim(
        n_samples=600, n_timesteps=10, hidden_confounding=False, seed=3
    )
    m = CausalTwin({"n_ensemble": 2, "epochs": 100, "hidden_dim": 64, "lr": 5e-3, "seed": 0})
    m.fit(d["data"], schema=d["schema"], verbose=False)
    err = abs(m.estimate_ate(d["data"]) - d["true_ate"])
    scale = abs(d["true_ate"]) + 1e-6
    assert err / scale < 0.5  # within 50% of a non-trivial effect
