"""
Reproducible tumour-growth (PK-PD) experiments backing the paper's benchmark table.

Uses the standard longitudinal causal benchmark (Geng et al. 2017 / CRN / Causal
Transformer), which is *simulated* precisely so that oracle counterfactuals exist
-- real observational data cannot supply the both-potential-outcomes ground truth
that PEHE / ITE error require.

Studies:
  (1) Main: effect recovery under sequential ignorability (sensitivity observed),
      CausalTwin g-computation vs two baselines (naive diff-in-means, linear
      S-learner).
  (2) Sensitivity: ATE bias as the latent chemo-sensitivity confounder is hidden.

Usage:  .venv/bin/python experiments/run_cancer_sim.py
"""

import os
import sys

os.environ.setdefault("CAUSALTWIN_SUPPRESS_NOTICE", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from causaltwin import CausalTwin
from causaltwin import evaluation as ev
from causaltwin.benchmarks import make_cancer_sim


def _flat(d, role_idx):
    return d["data"].numpy()[..., role_idx]


def naive_ate(d):
    """Baseline 1: marginal difference in means (ignores confounding)."""
    A = _flat(d, d["schema"].a_idx[0]).reshape(-1)
    Y = _flat(d, d["schema"].y_idx[0]).reshape(-1)
    return Y[A == 1].mean() - Y[A == 0].mean()


def s_learner_ite(d):
    """Baseline 2: pooled linear S-learner. Regress Y on [X_observed, A] and read
    the coefficient on A as the (homogeneous) ITE estimate. Adjusts for the
    observed covariates only -- honestly biased under hidden confounding."""
    s = d["schema"]
    obs = d["data"].numpy()
    X = obs[..., s.x_idx].reshape(-1, s.dim_x)
    A = obs[..., s.a_idx[0]].reshape(-1, 1)
    Y = obs[..., s.y_idx[0]].reshape(-1)
    feats = np.concatenate([X, A, np.ones_like(A)], axis=1)
    coef, *_ = np.linalg.lstsq(feats, Y, rcond=None)
    a_coef = coef[s.dim_x]  # coefficient on A
    return np.full(A.shape[0], a_coef)


def split_patients(n, seed, tr=0.7, va=0.15):
    """Patient-level 70/15/15 train/validation/test split (whole trajectories)."""
    idx = np.random.default_rng(1000 + seed).permutation(n)
    a = int(tr * n); b = a + int(va * n)
    return idx[:a], idx[a:b], idx[b:]  # train, val (reserved), test


def fit_model(data, schema, seed=0, n_ensemble=3, epochs=120):
    m = CausalTwin(
        {"n_ensemble": n_ensemble, "epochs": epochs, "hidden_dim": 64, "lr": 5e-3, "seed": seed}
    )
    m.fit(data, schema=schema, verbose=False)
    return m


def study_main(seed=1):
    # Out-of-sample: fit on train patients, evaluate on held-out TEST patients.
    d = make_cancer_sim(
        n_samples=1000, n_timesteps=12, hidden_confounding=False, seed=seed
    )
    s = d["schema"]
    tri, vai, tei = split_patients(d["data"].shape[0], seed)
    ite_te = np.asarray(d["true_ite"])[tei]
    ate_te = float(ite_te.mean())
    treated_te = d["data"][tei].numpy()[..., s.a_idx[0]] == 1

    # CausalTwin g-computation (fit on train, score on test)
    m = fit_model(d["data"][tri], s, n_ensemble=3, seed=seed)
    cate = m.estimate_cate(d["data"][tei])
    ct = ev.evaluate_causal(cate, ite_te, treated_mask=treated_te)

    # baselines: fit on train, evaluate against test truth
    d_tr = {"data": d["data"][tri], "schema": s}
    naive_err = abs(naive_ate(d_tr) - ate_te)
    sl = s_learner_ite(d_tr)
    sl_err = abs(sl.mean() - ate_te)
    sl_pehe = float(np.sqrt(np.mean((sl.mean() - ite_te.reshape(-1)) ** 2)))

    return {
        "true_ATE": ate_te,
        "CausalTwin_ATEerr": ct["eps_ATE"],
        "CausalTwin_sqrtPEHE": ct["sqrt_PEHE"],
        "Naive_ATEerr": naive_err,
        "SLearner_ATEerr": sl_err,
        "SLearner_sqrtPEHE": sl_pehe,
    }


def study_sensitivity(seed=2, n_ensemble=3, epochs=120):
    rows = []
    for alpha in [0.0, 0.5, 1.0, 2.0]:
        out = {"alpha": alpha}
        for hidden in (False, True):
            d = make_cancer_sim(
                n_samples=800, n_timesteps=12, hidden_confounding=hidden, seed=seed,
                propensity_confounding=alpha,
            )
            tri, vai, tei = split_patients(d["data"].shape[0], seed)
            m = fit_model(d["data"][tri], d["schema"], n_ensemble=n_ensemble, epochs=epochs, seed=seed)
            out["hidden" if hidden else "observed"] = abs(
                m.estimate_ate(d["data"][tei]) - float(np.asarray(d["true_ite"])[tei].mean())
            )
        rows.append(out)
    return rows


def _agg(values):
    """mean, std, and standard error over seeds."""
    a = np.asarray(values, dtype=float)
    n = max(len(a), 1)
    return a.mean(), a.std(ddof=1) if n > 1 else 0.0, (a.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0


def main():
    torch.manual_seed(0)
    seeds = [int(s) for s in os.environ.get("CT_SEEDS", "1,2,3,4,5").split(",")]

    print("\n##### CANCER SIM STUDY 1: EFFECT RECOVERY vs BASELINES #####")
    print(f"  (averaged over {len(seeds)} seeds: {seeds}; reporting mean +/- std)")
    keys = [
        "CausalTwin_ATEerr", "CausalTwin_sqrtPEHE",
        "SLearner_ATEerr", "SLearner_sqrtPEHE", "Naive_ATEerr",
    ]
    acc = {k: [] for k in keys}
    true_ate_vals = []
    for sd in seeds:
        r = study_main(seed=sd)
        true_ate_vals.append(r["true_ATE"])
        for k in keys:
            acc[k].append(r[k])
    m, s, _ = _agg(true_ate_vals)
    print(f"  {'true_ATE':<22} {m:.4f}")
    for k in keys:
        mean, std, sem = _agg(acc[k])
        print(f"  {k:<22} {mean:.4f} +/- {std:.4f}  (sem {sem:.4f})")

    print("\n##### CANCER SIM STUDY 2: HIDDEN-CONFOUNDING SENSITIVITY (ATE error) #####")
    print(f"  (averaged over {len(seeds)} seeds; n_ensemble=3; mean +/- std)")
    # accumulate per-alpha across seeds
    per_alpha = {}
    for sd in seeds:
        for r in study_sensitivity(seed=sd):
            per_alpha.setdefault(r["alpha"], {"observed": [], "hidden": []})
            per_alpha[r["alpha"]]["observed"].append(r["observed"])
            per_alpha[r["alpha"]]["hidden"].append(r["hidden"])
    print(f"  {'alpha':<8}{'U observed':<22}{'U hidden':<22}")
    for alpha in sorted(per_alpha):
        om, os_, _ = _agg(per_alpha[alpha]["observed"])
        hm, hs, _ = _agg(per_alpha[alpha]["hidden"])
        print(f"  {alpha:<8}{om:.4f} +/- {os_:<12.4f}{hm:.4f} +/- {hs:<12.4f}")
    print("\nDONE")


if __name__ == "__main__":
    main()
