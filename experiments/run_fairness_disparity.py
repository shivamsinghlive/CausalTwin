"""
Causal-fairness decision experiment: can CausalTwin recover a *treatment-effect
disparity* across a protected group that a correlational check gets wrong?

Setup (tumour-growth benchmark, sequential ignorability holds -- sensitivity is
observed):
  * A binary protected group G is added. For G=1 chemotherapy is causally LESS
    effective (``group_effect_gap`` shrinks the cell-kill) -- a real effect
    disparity we want to detect.
  * G=1 is ALSO treated more aggressively as a function of tumour volume
    (``group_confound_gap``), so the confounding structure differs by group.

Three ways to ask "does treatment help group 1 less than group 0?":
  (A) Correlational within-group check: E[Y|A=1,G]-E[Y|A=0,G]. Because sicker
      (higher-volume) patients are treated more -- and more so in group 1 -- this
      is confounded and gets the disparity's SIGN wrong.
  (B) CausalTwin, default discovery. NOTE: the DAG-masked SCM only lets Y depend
      on discovered parents, and Gaussian-BIC discovery does NOT recover the
      weak G->Y (effect-modifier) edge, so the outcome equation never sees the
      group and the estimated disparity collapses to ~0. Honest failure mode.
  (C) CausalTwin, with the G->Y edge injected as domain knowledge (a protected
      attribute is allowed to modify the treatment effect). Now per-group CATE
      can differ: it recovers the correct sign / disadvantaged group and beats
      naive by a wide margin, though it currently overshoots the magnitude.

Takeaway: the causal-fairness hook is real but conditional -- it needs the group
treated as an effect modifier (domain edge or better discovery), and magnitude
calibration is future work. That is the honest input to the A/B/C decision.

Usage:  .venv/bin/python experiments/run_fairness_disparity.py
"""

import os
import sys

os.environ.setdefault("CAUSALTWIN_SUPPRESS_NOTICE", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from causaltwin import CausalTwin
from causaltwin.benchmarks import make_cancer_sim


def naive_within_group_effects(d):
    """Correlational check: within-group difference in means (confounded)."""
    s = d["schema"]
    obs = d["data"].numpy()
    T = obs.shape[1]
    A = obs[..., s.a_idx[0]].reshape(-1)
    Y = obs[..., s.y_idx[0]].reshape(-1)
    G = np.repeat(d["group"], T)  # static group expanded over timesteps
    eff = {}
    for g in (0, 1):
        m = G == g
        eff[g] = Y[(A == 1) & m].mean() - Y[(A == 0) & m].mean()
    return eff[0], eff[1], eff[1] - eff[0]


def causaltwin_group_effects(m, d):
    """g-computation: mean per-patient CATE within each group."""
    cate = m.estimate_cate(d["data"])  # (n, T)
    G = d["group"]
    e0 = float(cate[G == 0].mean())
    e1 = float(cate[G == 1].mean())
    return e0, e1, e1 - e0


def main():
    torch.manual_seed(0)
    d = make_cancer_sim(
        n_samples=1200, n_timesteps=12, hidden_confounding=False, seed=5,
        with_group=True, group_effect_gap=-0.6, group_confound_gap=1.5,
    )
    s = d["schema"]
    gi, ai, yi = s.x_idx[1], s.a_idx[0], s.y_idx[0]  # group, treatment, outcome
    cfg = {"n_ensemble": 3, "epochs": 140, "hidden_dim": 64, "lr": 5e-3, "seed": 0}

    # (B) default discovery
    m_def = CausalTwin(dict(cfg))
    m_def.fit(d["data"], schema=s, verbose=False)

    # (C) inject the group->outcome effect-modifier edge (domain knowledge)
    m_dom = CausalTwin(dict(cfg))
    m_dom.fit(d["data"], schema=s, known_edges=[(gi, yi), (gi, ai)], verbose=False)

    t0, t1, t_disp = d["true_ate_group0"], d["true_ate_group1"], d["true_disparity"]
    b0, b1, b_disp = causaltwin_group_effects(m_def, d)
    c0, c1, c_disp = causaltwin_group_effects(m_dom, d)
    n0, n1, n_disp = naive_within_group_effects(d)
    g_to_y_discovered = bool(m_def.discovery["intra_adj"][gi, yi])

    print("\n##### CAUSAL-FAIRNESS: TREATMENT-EFFECT DISPARITY ACROSS GROUPS #####")
    print("  (effect is negative = tumour shrinks; group 1 should benefit LESS)\n")
    print(f"  {'':<30}{'group 0':>9}{'group 1':>9}{'disparity(1-0)':>16}")
    print(f"  {'ORACLE (truth)':<30}{t0:>9.3f}{t1:>9.3f}{t_disp:>16.3f}")
    print(f"  {'CausalTwin (default discovery)':<30}{b0:>9.3f}{b1:>9.3f}{b_disp:>16.3f}")
    print(f"  {'CausalTwin (G->Y domain edge)':<30}{c0:>9.3f}{c1:>9.3f}{c_disp:>16.3f}")
    print(f"  {'Naive within-group':<30}{n0:>9.3f}{n1:>9.3f}{n_disp:>16.3f}")

    print(f"\n  G->Y edge recovered by default discovery? {g_to_y_discovered}")
    print("  --- |disparity error| vs oracle ---")
    print(f"  CausalTwin (default)     : {abs(b_disp - t_disp):.3f}  (collapses to ~0)")
    print(f"  CausalTwin (domain edge) : {abs(c_disp - t_disp):.3f}")
    print(f"  Naive                    : {abs(n_disp - t_disp):.3f}")

    sign_ok = (c_disp > 0) == (t_disp > 0)
    beats_naive = abs(c_disp - t_disp) < abs(n_disp - t_disp)
    naive_wrong_sign = (n_disp > 0) != (t_disp > 0)
    print("\n  VERDICT:")
    print(f"    domain-edge model gets disparity SIGN right : {sign_ok}")
    print(f"    domain-edge model beats naive on magnitude  : {beats_naive}")
    print(f"    naive gets the disparity sign WRONG         : {naive_wrong_sign}")
    print("    => hook is REAL but conditional on treating group as an effect")
    print("       modifier; magnitude calibration is future work.")
    print("\nDONE")


if __name__ == "__main__":
    main()
