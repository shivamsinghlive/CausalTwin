"""
IHDP semi-synthetic benchmark: out-of-sample treatment-effect recovery.

Real infant-health covariates with simulated (known) effects, using the standard
train/test replications. For each replication we fit on the training units and
report PEHE / ATE error on the held-out TEST units (out-of-sample), averaged over
replications. A linear S-learner is the correlational comparator.
"""

import os
import sys

os.environ.setdefault("CAUSALTWIN_SUPPRESS_NOTICE", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from causaltwin import CausalTwin
from causaltwin.benchmarks.ihdp import load_ihdp

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
TRAIN = os.path.join(DATA, "ihdp_npci_1-100.train.npz")
TEST = os.path.join(DATA, "ihdp_npci_1-100.test.npz")


def _dup(data):
    """Duplicate the single slice to a 2-step tensor so the transition fitter runs."""
    return torch.cat([data, data], dim=1)


def s_learner_ite(tr):
    """Linear S-learner: regress Y on [X, A]; coefficient on A is the (constant) ITE."""
    s = tr["schema"]
    obs = tr["data"].numpy()[:, 0, :]  # (n, F)
    X = obs[:, s.x_idx]
    A = obs[:, s.a_idx[0]:s.a_idx[0] + 1]
    Y = obs[:, s.y_idx[0]]
    feats = np.concatenate([X, A, np.ones_like(A)], axis=1)
    coef, *_ = np.linalg.lstsq(feats, Y, rcond=None)
    return float(coef[s.dim_x])


def pehe(cate, ite):
    return float(np.sqrt(np.mean((np.asarray(cate).reshape(-1) - np.asarray(ite).reshape(-1)) ** 2)))


def eps_ate(cate, ite):
    return float(abs(np.asarray(cate).reshape(-1).mean() - np.asarray(ite).reshape(-1).mean()))


def run_replication(rep, epochs=150, n_ensemble=3):
    tr = load_ihdp(TRAIN, rep)
    te = load_ihdp(TEST, rep)
    m = CausalTwin({
        "intra_adj": tr["intra_adj"], "inter_adj": tr["inter_adj"],
        "n_ensemble": n_ensemble, "epochs": epochs, "hidden_dim": 64, "lr": 5e-3,
        "seed": rep,
    })
    m.fit(_dup(tr["data"]), schema=tr["schema"], verbose=False)

    cate_tr = m.estimate_cate(tr["data"])
    cate_te = m.estimate_cate(te["data"])
    sl = s_learner_ite(tr)
    return {
        "ct_pehe_in": pehe(cate_tr, tr["true_ite"]),
        "ct_ate_in": eps_ate(cate_tr, tr["true_ite"]),
        "ct_pehe_out": pehe(cate_te, te["true_ite"]),
        "ct_ate_out": eps_ate(cate_te, te["true_ite"]),
        "sl_pehe_out": pehe(np.full_like(te["true_ite"], sl), te["true_ite"]),
        "sl_ate_out": eps_ate(np.full_like(te["true_ite"], sl), te["true_ite"]),
        "cate_te": np.asarray(cate_te).reshape(-1),
        "ite_te": np.asarray(te["true_ite"]).reshape(-1),
    }


def main():
    R = int(os.environ.get("IHDP_REPS", "20"))
    torch.manual_seed(0)
    keys = ["ct_pehe_in", "ct_ate_in", "ct_pehe_out", "ct_ate_out", "sl_pehe_out", "sl_ate_out"]
    acc = {k: [] for k in keys}
    pooled_cate, pooled_ite = [], []
    for rep in range(R):
        r = run_replication(rep)
        for k in keys:
            acc[k].append(r[k])
        pooled_cate.append(r["cate_te"]); pooled_ite.append(r["ite_te"])
        print(f"  rep {rep:>3}: test sqrtPEHE {r['ct_pehe_out']:.3f}  eps_ATE {r['ct_ate_out']:.3f}")
    print(f"\n##### IHDP (real covariates), {R} replications, mean +/- std #####")

    def med(k):
        a = np.array(acc[k]); return np.median(a), np.percentile(a, 25), np.percentile(a, 75)

    def mn(k):
        a = np.array(acc[k]); return a.mean(), a.std(ddof=1) if len(a) > 1 else 0.0
    print("  (IHDP is right-skewed across replications; median/IQR is the robust summary)")
    for label, kp, ka in [
        ("CausalTwin (in-sample) ", "ct_pehe_in", "ct_ate_in"),
        ("CausalTwin (TEST/out)  ", "ct_pehe_out", "ct_ate_out"),
        ("Linear S-learner (TEST)", "sl_pehe_out", "sl_ate_out"),
    ]:
        pmd, plo, phi = med(kp); pmn, pstd = mn(kp)
        amd, alo, ahi = med(ka); amn, astd = mn(ka)
        print(f"  {label}  sqrtPEHE median {pmd:.3f} [IQR {plo:.3f},{phi:.3f}] mean {pmn:.3f}"
              f"   eps_ATE median {amd:.3f} [IQR {alo:.3f},{ahi:.3f}] mean {amn:.3f}")

    # figure: estimated vs true ITE on pooled held-out test units
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 11,
            "axes.spines.top": False, "axes.spines.right": False,
            "axes.grid": True, "grid.alpha": 0.25})
        c = np.concatenate(pooled_cate); t = np.concatenate(pooled_ite)
        idx = np.random.default_rng(0).choice(c.size, size=min(3000, c.size), replace=False)
        r = float(np.corrcoef(c, t)[0, 1])
        fig, ax = plt.subplots(figsize=(4.4, 4.2))
        lo, hi = min(c[idx].min(), t[idx].min()), max(c[idx].max(), t[idx].max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, label=r"perfect ($\hat\tau=\tau$)")
        ax.scatter(t[idx], c[idx], s=6, alpha=0.25, color="#2a9d8f", edgecolors="none")
        ax.set_xlabel(r"true effect $\tau$"); ax.set_ylabel(r"estimated effect $\hat\tau$")
        ax.set_title("IHDP: estimated vs. true effect (held-out)")
        ax.text(0.05, 0.93, f"$r={r:.3f}$", transform=ax.transAxes, va="top", fontsize=10)
        ax.legend(loc="lower right")
        out = os.path.join(os.path.dirname(DATA), "paper", "fig_ihdp.pdf")
        fig.savefig(out); print("saved", out)
    except Exception as e:
        print("figure skipped:", e)
    print("DONE")


if __name__ == "__main__":
    main()
