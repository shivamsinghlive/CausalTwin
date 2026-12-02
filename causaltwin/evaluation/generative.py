"""Generative-quality metrics (shared axis; applies to ModalTwin and CausalTwin).

Implemented directly with numpy / scipy / scikit-learn so the suite installs and
runs without heavy optional packages. Where a canonical library exists it is named
in the docstring and can be swapped in.

Groups: fidelity, ML-utility (TSTR/TRTS), privacy, diversity, calibration,
fairness, explainability.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import entropy as scipy_entropy
from scipy.stats import wasserstein_distance
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.neighbors import NearestNeighbors


# ---------------------------------------------------------------- fidelity
def mmd_rbf(X, Y, gamma=None) -> float:
    """Maximum Mean Discrepancy with an RBF kernel (Gretton et al. 2012)."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    if X.ndim == 1:
        X, Y = X[:, None], Y[:, None]
    if gamma is None:
        gamma = 1.0 / X.shape[1]

    def k(A, B):
        d = np.sum(A**2, 1)[:, None] + np.sum(B**2, 1)[None, :] - 2 * A @ B.T
        return np.exp(-gamma * d)

    return float(k(X, X).mean() + k(Y, Y).mean() - 2 * k(X, Y).mean())


def wasserstein_per_feature(X, Y):
    """Mean 1-D Wasserstein distance across features."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    if X.ndim == 1:
        X, Y = X[:, None], Y[:, None]
    return float(np.mean([wasserstein_distance(X[:, j], Y[:, j]) for j in range(X.shape[1])]))


def js_divergence(x, y, bins=30) -> float:
    """Jensen-Shannon divergence between 1-D empirical distributions."""
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
    px, _ = np.histogram(x, bins=bins, range=(lo, hi), density=True)
    py, _ = np.histogram(y, bins=bins, range=(lo, hi), density=True)
    px, py = px + 1e-12, py + 1e-12
    px, py = px / px.sum(), py / py.sum()
    m = 0.5 * (px + py)
    return float(0.5 * scipy_entropy(px, m) + 0.5 * scipy_entropy(py, m))


# ---------------------------------------------------------------- ML utility
def tstr_trts(real_X, real_y, synth_X, synth_y, task="classification"):
    """Train-on-Synthetic-Test-on-Real and the reverse (Esteban et al. 2017).

    Returns AUROC for both directions and the utility ratio TSTR/real-on-real.
    """
    def fit_score(Xtr, ytr, Xte, yte):
        clf = RandomForestClassifier(n_estimators=100, random_state=0)
        clf.fit(Xtr, ytr)
        proba = clf.predict_proba(Xte)[:, 1]
        return roc_auc_score(yte, proba)

    real_auc = fit_score(real_X, real_y, real_X, real_y)
    tstr = fit_score(synth_X, synth_y, real_X, real_y)
    trts = fit_score(real_X, real_y, synth_X, synth_y)
    return {
        "real_on_real_auc": real_auc,
        "tstr_auc": tstr,
        "trts_auc": trts,
        "utility_ratio": tstr / real_auc if real_auc > 0 else float("nan"),
    }


# ---------------------------------------------------------------- privacy
def distance_to_closest_record(synth, real):
    """DCR: distribution of nearest-neighbour distances synth->real (higher safer)."""
    nn = NearestNeighbors(n_neighbors=1).fit(np.asarray(real, float))
    d, _ = nn.kneighbors(np.asarray(synth, float))
    d = d.ravel()
    return {"dcr_mean": float(d.mean()), "dcr_min": float(d.min()), "dcr_5pct": float(np.percentile(d, 5))}


def nndr(synth, real):
    """Nearest-Neighbour Distance Ratio (5th percentile; low => memorization)."""
    nn = NearestNeighbors(n_neighbors=2).fit(np.asarray(real, float))
    d, _ = nn.kneighbors(np.asarray(synth, float))
    ratio = d[:, 0] / (d[:, 1] + 1e-12)
    return {"nndr_mean": float(ratio.mean()), "nndr_5pct": float(np.percentile(ratio, 5))}


def membership_inference_auc(train_real, holdout_real, synth):
    """Simple distance-based membership-inference attack (Shokri et al. 2017 style).

    A record is 'member' if it is closer to the synthetic set than a holdout record
    is. AUROC near 0.5 => good privacy; near 1.0 => leakage.
    """
    nn = NearestNeighbors(n_neighbors=1).fit(np.asarray(synth, float))
    d_tr, _ = nn.kneighbors(np.asarray(train_real, float))
    d_ho, _ = nn.kneighbors(np.asarray(holdout_real, float))
    scores = np.concatenate([-d_tr.ravel(), -d_ho.ravel()])  # closer => higher member score
    labels = np.concatenate([np.ones(len(d_tr)), np.zeros(len(d_ho))])
    return {"mia_auc": float(roc_auc_score(labels, scores))}


# ---------------------------------------------------------------- diversity
def coverage_precision_recall(real, synth, k=5):
    """Improved precision/recall & coverage (Kynkaanniemi et al. 2019; Naeem 2020)."""
    real, synth = np.asarray(real, float), np.asarray(synth, float)
    nn_real = NearestNeighbors(n_neighbors=k + 1).fit(real)
    real_radii = nn_real.kneighbors(real)[0][:, -1]
    # precision: synth points inside any real manifold ball
    d_sr, idx_sr = nn_real.kneighbors(synth)
    precision = float(np.mean(d_sr[:, 0] <= real_radii[idx_sr[:, 0]]))
    # coverage: fraction of real points with a synth neighbour within their ball
    nn_synth = NearestNeighbors(n_neighbors=1).fit(synth)
    d_rs, _ = nn_synth.kneighbors(real)
    coverage = float(np.mean(d_rs[:, 0] <= real_radii))
    return {"precision": precision, "coverage": coverage}


def feature_entropy(synth, bins=30) -> float:
    synth = np.asarray(synth, float)
    if synth.ndim == 1:
        synth = synth[:, None]
    ents = []
    for j in range(synth.shape[1]):
        h, _ = np.histogram(synth[:, j], bins=bins, density=True)
        h = h + 1e-12
        ents.append(scipy_entropy(h / h.sum()))
    return float(np.mean(ents))


# ---------------------------------------------------------------- calibration
def expected_calibration_error(y_true, y_prob, n_bins=10) -> float:
    """ECE (Naeini et al. 2015; Guo et al. 2017)."""
    y_true, y_prob = np.asarray(y_true, float).ravel(), np.asarray(y_prob, float).ravel()
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        m = (y_prob > bins[b]) & (y_prob <= bins[b + 1])
        if m.sum() == 0:
            continue
        acc = y_true[m].mean()
        conf = y_prob[m].mean()
        ece += (m.sum() / len(y_prob)) * abs(acc - conf)
    return float(ece)


def brier(y_true, y_prob) -> float:
    return float(brier_score_loss(np.asarray(y_true).ravel(), np.asarray(y_prob).ravel()))


# ---------------------------------------------------------------- fairness
def demographic_parity_difference(y_pred, group) -> float:
    """|P(yhat=1|g=1) - P(yhat=1|g=0)| (Dwork et al. 2012; Barocas et al.)."""
    y, g = np.asarray(y_pred).ravel(), np.asarray(group).ravel()
    return float(abs(y[g == 1].mean() - y[g == 0].mean()))


def equal_opportunity_difference(y_pred, y_true, group) -> float:
    """|TPR(g=1) - TPR(g=0)| (Hardt et al. 2016)."""
    y, t, g = np.asarray(y_pred).ravel(), np.asarray(y_true).ravel(), np.asarray(group).ravel()

    def tpr(mask):
        pos = mask & (t == 1)
        return y[pos].mean() if pos.sum() else 0.0

    return float(abs(tpr(g == 1) - tpr(g == 0)))


# ---------------------------------------------------------------- explainability
def feature_importance_similarity(real_X, real_y, synth_X, synth_y) -> float:
    """Cosine similarity of model feature-importance learned on real vs synthetic.

    Uses logistic-regression coefficients as a light, deterministic proxy for SHAP
    global importance; swap in SHAP/Captum for the full method.
    """
    def importance(X, y):
        clf = LogisticRegression(max_iter=500).fit(X, y)
        w = np.abs(clf.coef_.ravel())
        return w / (np.linalg.norm(w) + 1e-12)

    a, b = importance(real_X, real_y), importance(synth_X, synth_y)
    return float(np.dot(a, b))
