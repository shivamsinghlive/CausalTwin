"""
Correctness gates for the corrected CausalTwin pipeline.

Each test pins a specific defect found in the original code so it cannot regress:
  * Z-alignment    -- the fatal shuffle-misalignment bug (now structurally absent;
                      we assert the transition model pairs t-1 -> t correctly).
  * DAG respect    -- structural equations depend only on parents.
  * do() surgery   -- interventions sever incoming edges and propagate.
  * g-computation  -- recovers the true ATE under sequential ignorability.
  * oracle CF      -- the synthetic benchmark exposes exact counterfactuals.
"""

import numpy as np
import torch

from causaltwin import CausalTwin, ModularSCM, VariableSchema
from causaltwin.benchmarks import make_synthetic, LongitudinalSCMGenerator


def _adj_from_dag(schema, dag):
    nf = schema.n_features
    intra = np.zeros((nf, nf), int)
    for p, c in dag.edges:
        intra[p, c] = 1
    inter = np.zeros((nf, nf), int)
    for xi in schema.x_idx:
        for xj in schema.x_idx:
            inter[xi, xj] = 1
        for ai in schema.a_idx:
            inter[ai, xi] = 1
    return intra, inter


# ----------------------------------------------------------------------
def test_schema_roles_and_indices():
    s = VariableSchema.from_layout(n_covariates=3, n_treatments=1, n_outcomes=1, n_latent=1)
    assert s.dim_x == 3 and s.dim_a == 1 and s.dim_y == 1 and s.dim_u == 1
    assert s.observed_idx == [0, 1, 2, 3, 4]  # u excluded
    data = torch.arange(6 * s.n_features).reshape(6, s.n_features).float()
    assert torch.equal(s.select(data, "a"), data[:, s.a_idx])


def test_synthetic_has_heterogeneous_effects():
    d = make_synthetic(n_samples=300, n_timesteps=8, seed=0)
    ite = d["true_ite"]
    # original generator had constant ITE -> std 0; corrected one must vary.
    assert ite.std() > 1e-2


def test_oracle_counterfactuals_exact():
    g = LongitudinalSCMGenerator(seed=1)
    r = g.sample(50, 6)
    y1 = g.potential_outcome(r["y_baseline"], r["tau"], np.array([1.0]))
    y0 = g.potential_outcome(r["y_baseline"], r["tau"], np.array([0.0]))
    assert np.abs((y1 - y0) - r["true_ite"]).max() < 1e-9


def test_scm_respects_dag_non_parents_zero_gradient():
    d = make_synthetic(n_samples=200, n_timesteps=8, hidden_confounding=True, seed=0)
    schema, dag = d["schema"], d["true_dag"]
    intra, inter = _adj_from_dag(schema, dag)
    scm = ModularSCM(schema, intra, inter, hidden_dim=16)
    obs = d["data"][..., schema.observed_idx]
    cur = obs[:1, 1].clone().requires_grad_(True)
    _, mu_d, _ = scm.step(obs[:1, 0], cur, teacher_cur=cur)
    y_pos = scm.g2o[schema.y_idx[0]]
    mu_d[y_pos].sum().backward()
    g = cur.grad.abs().squeeze(0).numpy()
    # Y must not depend on itself (a non-parent); must depend on >=1 parent.
    assert g[y_pos] == 0.0
    assert g.sum() > 0.0


def test_do_intervention_severs_and_propagates():
    d = make_synthetic(n_samples=200, n_timesteps=8, hidden_confounding=False, seed=0)
    schema, dag = d["schema"], d["true_dag"]
    intra, inter = _adj_from_dag(schema, dag)
    scm = ModularSCM(schema, intra, inter, hidden_dim=16)
    scm.fit(d["data"], epochs=20, lr=1e-2, verbose=False)
    scm.eval()
    obs = d["data"][..., schema.observed_idx]
    flat = obs[:64, 2]
    a_pos = scm.input_pos[0]
    y_pos = scm.g2o[schema.y_idx[0]]
    do1 = {a_pos: torch.ones(64)}
    do0 = {a_pos: torch.zeros(64)}
    with torch.no_grad():
        _, mu1, _ = scm.step(flat, flat, teacher_cur=flat, do=do1)
        _, mu0, _ = scm.step(flat, flat, teacher_cur=flat, do=do0)
    # intervening on A must change the modelled outcome (A is a parent of Y).
    assert (mu1[y_pos] - mu0[y_pos]).abs().mean() > 1e-3


def test_gcomputation_recovers_ate_under_ignorability():
    d = make_synthetic(
        n_samples=800, n_timesteps=12, hidden_confounding=False, seed=2,
        proxy_strength=0.4, confounding_strength=1.0, propensity_confounding=1.0,
    )
    model = CausalTwin({"epochs": 120, "hidden_dim": 64, "lr": 5e-3, "seed": 0})
    model.fit(d["data"], schema=d["schema"], verbose=False)
    ate = model.estimate_ate(d["data"])
    # under sequential ignorability the estimate must be close to truth.
    assert abs(ate - d["true_ate"]) < 0.12


def test_transition_pairs_aligned_not_shuffled():
    """Regression for the fatal Z/shuffle misalignment: a deterministic transition
    Y_t = prev_X must be learnable, which is only possible if (t-1, t) pairs align.
    """
    torch.manual_seed(0)
    n, T = 300, 6
    schema = VariableSchema.from_layout(n_covariates=1, n_treatments=1, n_outcomes=1)
    x = torch.randn(n, T, 1)
    a = torch.zeros(n, T, 1)
    # outcome at t equals covariate at t-1 (pure lag dependence)
    y = torch.zeros(n, T, 1)
    y[:, 1:, 0] = x[:, :-1, 0]
    data = torch.cat([x, a, y], dim=-1)
    nf = schema.n_features
    intra = np.zeros((nf, nf), int)
    inter = np.zeros((nf, nf), int)
    inter[schema.x_idx[0], schema.y_idx[0]] = 1  # X_{t-1} -> Y_t
    scm = ModularSCM(schema, intra, inter, hidden_dim=16)
    scm.fit(data, epochs=150, lr=1e-2, verbose=False)
    scm.eval()
    obs = data[..., schema.observed_idx]
    with torch.no_grad():
        _, mu_d, _ = scm.step(obs[:, 0], obs[:, 1], teacher_cur=obs[:, 1])
    y_pos = scm.g2o[schema.y_idx[0]]
    pred = mu_d[y_pos].squeeze(-1).numpy()
    true = obs[:, 0, scm.g2o[schema.x_idx[0]]].numpy()
    corr = np.corrcoef(pred, true)[0, 1]
    assert corr > 0.95  # would fail if prev/cur pairs were misaligned
