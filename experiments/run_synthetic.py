"""
Reproducible synthetic experiments backing the paper's tables.

Runs three studies and prints a compact, copy-pasteable results block:
  (1) Main: effect recovery under sequential ignorability (U observed).
  (2) Sensitivity: bias as confounding becomes hidden (U observed vs hidden,
      swept over confounding strength).
  (3) Discovery quality + uncertainty calibration + generative quality.

Usage:  CAUSALTWIN_SUPPRESS_NOTICE=1 .venv/bin/python experiments/run_synthetic.py
"""

import os
import sys

os.environ.setdefault("CAUSALTWIN_SUPPRESS_NOTICE", "1")

# Allow `python experiments/run_synthetic.py` from the repo root without an
# editable install: put the project root on sys.path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from causaltwin import CausalTwin
from causaltwin import evaluation as ev
from causaltwin.benchmarks import make_synthetic


def naive_ate(d):
    obs = d["data"].numpy()
    A = obs[..., d["schema"].a_idx[0]]
    Y = obs[..., d["schema"].y_idx[0]]
    return Y[A == 1].mean() - Y[A == 0].mean()


def fit_model(d, seed=0, n_ensemble=1, epochs=120):
    m = CausalTwin(
        {"n_ensemble": n_ensemble, "epochs": epochs, "hidden_dim": 64, "lr": 5e-3, "seed": seed}
    )
    m.fit(d["data"], schema=d["schema"], verbose=False)
    return m


def study_main(seed=1):
    d = make_synthetic(
        n_samples=1000, n_timesteps=12, hidden_confounding=False, seed=seed,
        proxy_strength=0.4, confounding_strength=1.0, propensity_confounding=1.0,
    )
    m = fit_model(d, n_ensemble=3)
    cate = m.estimate_cate(d["data"])
    obs = d["data"].numpy()
    treated = obs[..., d["schema"].a_idx[0]] == 1
    res = ev.evaluate_causal(cate, d["true_ite"], treated_mask=treated)
    res["naive_eps_ATE"] = abs(naive_ate(d) - d["true_ate"])
    res["true_ATE"] = d["true_ate"]
    res["est_ATE"] = float(cate.mean())
    return res


def study_sensitivity(seed=2):
    rows = []
    for gamma in [0.5, 1.0, 2.0, 4.0]:
        out = {"gamma": gamma}
        for hidden in (False, True):
            d = make_synthetic(
                n_samples=800, n_timesteps=12, hidden_confounding=hidden, seed=seed,
                proxy_strength=0.1, confounding_strength=gamma, propensity_confounding=gamma,
                noise_y=0.2,
            )
            m = fit_model(d, n_ensemble=1, epochs=120)
            err = abs(m.estimate_ate(d["data"]) - d["true_ate"])
            out["hidden" if hidden else "observed"] = err
        rows.append(out)
    return rows


def study_aux(seed=3):
    d = make_synthetic(
        n_samples=800, n_timesteps=12, hidden_confounding=False, seed=seed, proxy_strength=0.4
    )
    schema = d["schema"]
    m = fit_model(d, n_ensemble=2)

    # discovery: did we recover key edges?
    intra = m.discovery["intra_adj"]
    a, y = schema.a_idx[0], schema.y_idx[0]
    a_to_y = bool(intra[a, y])
    x_to_y = int(sum(intra[xi, y] for xi in schema.x_idx))
    x_to_a = int(sum(intra[xi, a] for xi in schema.x_idx))

    # uncertainty calibration: the outcome model's one-step predictive distribution
    # p(Y_t | parents) vs the realized Y_t (teacher-forced parents).
    from causaltwin.evaluation import uncertainty as U

    scm0 = m.ensemble[0]
    scm0.eval()
    obs_t = d["data"][..., schema.observed_idx]
    cur = obs_t[:, 1:].reshape(-1, scm0.n_obs)
    prev = obs_t[:, :-1].reshape(-1, scm0.n_obs)
    y_pos = scm0.g2o[schema.y_idx[0]]
    with torch.no_grad():
        _, mu_d, logsig_d = scm0.step(prev, cur, teacher_cur=cur)
    mu_y = mu_d[y_pos].squeeze(-1).numpy()
    sd_y = torch.exp(logsig_d[y_pos]).squeeze(-1).numpy()
    realized = cur[:, y_pos].numpy()
    picp = U.interval_coverage(realized, mu_y, sd_y, 0.95)
    picp["CRPS"] = U.crps_gaussian(realized, mu_y, sd_y)

    # generative quality
    real = d["data"][..., schema.observed_idx].reshape(-1, len(schema.observed_idx)).numpy()
    inits = d["data"][:200, 0, schema.observed_idx]
    synth_rows = []
    rng = np.random.RandomState(0)
    for i in range(inits.shape[0]):
        r = m.generate_twin(inits[i], horizon=12, regime=float(rng.binomial(1, 0.5)), n_mc=1)
        synth_rows.append(r["trajectories"][0])
    synth = np.concatenate(synth_rows, axis=0)
    half = len(real) // 2
    gen = ev.evaluate_generative(
        real[:half], synth, holdout_X=real[half:]
    )
    return {
        "discovery": {"A->Y": a_to_y, "#X->Y": x_to_y, "#X->A": x_to_a},
        "calibration": picp,
        "generative": {k: gen[k] for k in ["MMD_rbf", "Wasserstein", "mia_auc", "diversity_coverage"]},
    }


def main():
    torch.manual_seed(0)
    print("\n##### STUDY 1: EFFECT RECOVERY UNDER IGNORABILITY #####")
    s1 = study_main()
    for k, v in s1.items():
        print(f"  {k:<22} {v:.4f}" if isinstance(v, float) else f"  {k:<22} {v}")

    print("\n##### STUDY 2: HIDDEN-CONFOUNDING SENSITIVITY (ATE error) #####")
    print(f"  {'gamma':<8}{'U observed':<14}{'U hidden':<12}")
    for r in study_sensitivity():
        print(f"  {r['gamma']:<8}{r['observed']:<14.4f}{r['hidden']:<12.4f}")

    print("\n##### STUDY 3: DISCOVERY / CALIBRATION / GENERATIVE #####")
    s3 = study_aux()
    print("  discovery:", s3["discovery"])
    print("  calibration:", {k: round(v, 3) for k, v in s3["calibration"].items()})
    print("  generative:", {k: round(v, 4) for k, v in s3["generative"].items()})
    print("\nDONE")


if __name__ == "__main__":
    main()
