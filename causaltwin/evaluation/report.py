"""Convenience runners that assemble the full metric table for the paper."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from . import causal, generative, trajectory, uncertainty


def evaluate_causal(
    cate_pred,
    ite_true,
    *,
    treated_mask=None,
    y_true=None,
    pred_mu=None,
    pred_sigma=None,
    real_trajs=None,
    synth_trajs=None,
    cf_pred=None,
    cf_true=None,
) -> Dict[str, float]:
    """Causal-validity metrics. Optional args enable the relevant rows."""
    out: Dict[str, float] = {
        "sqrt_PEHE": causal.sqrt_pehe(cate_pred, ite_true),
        "eps_ATE": causal.abs_ate_error(cate_pred, ite_true),
    }
    if treated_mask is not None:
        out["eps_ATT"] = causal.abs_att_error(cate_pred, ite_true, treated_mask)
    if cf_pred is not None and cf_true is not None:
        nrmse = causal.counterfactual_nrmse_per_horizon(cf_pred, cf_true)
        out["cf_nRMSE_mean"] = float(np.mean(nrmse))
        out["cf_nRMSE_per_horizon"] = nrmse.tolist()
    if real_trajs is not None and synth_trajs is not None:
        out["DTW"] = trajectory.mean_dtw(real_trajs, synth_trajs)
        out["trajectory_MSE"] = trajectory.trajectory_mse(real_trajs, synth_trajs)
    if y_true is not None and pred_mu is not None and pred_sigma is not None:
        out["NLL"] = uncertainty.gaussian_nll(y_true, pred_mu, pred_sigma)
        out["CRPS"] = uncertainty.crps_gaussian(y_true, pred_mu, pred_sigma)
        cov = uncertainty.interval_coverage(y_true, pred_mu, pred_sigma, 0.95)
        out["PICP_95"] = cov["coverage"]
        out["calibration_error"] = cov["calibration_error"]
    return out


def evaluate_generative(
    real_X,
    synth_X,
    *,
    real_y=None,
    synth_y=None,
    holdout_X=None,
    group=None,
    y_prob=None,
) -> Dict[str, float]:
    """Generative-quality metrics shared with ModalTwin."""
    out: Dict[str, float] = {
        "MMD_rbf": generative.mmd_rbf(real_X, synth_X),
        "Wasserstein": generative.wasserstein_per_feature(real_X, synth_X),
        "feature_entropy": generative.feature_entropy(synth_X),
    }
    out.update({f"diversity_{k}": v for k, v in generative.coverage_precision_recall(real_X, synth_X).items()})
    out.update(generative.distance_to_closest_record(synth_X, real_X))
    out.update(generative.nndr(synth_X, real_X))
    if holdout_X is not None:
        out.update(generative.membership_inference_auc(real_X, holdout_X, synth_X))
    if real_y is not None and synth_y is not None:
        out.update(generative.tstr_trts(real_X, real_y, synth_X, synth_y))
        out["feat_importance_sim"] = generative.feature_importance_similarity(
            real_X, real_y, synth_X, synth_y
        )
    if y_prob is not None and real_y is not None:
        out["ECE"] = generative.expected_calibration_error(real_y, y_prob)
        out["Brier"] = generative.brier(real_y, y_prob)
    if group is not None and y_prob is not None:
        yhat = (np.asarray(y_prob).ravel() > 0.5).astype(int)
        out["demographic_parity_diff"] = generative.demographic_parity_difference(yhat, group)
        if real_y is not None:
            out["equal_opportunity_diff"] = generative.equal_opportunity_difference(yhat, real_y, group)
    return out


def format_report(title: str, metrics: Dict[str, float]) -> str:
    lines = ["=" * 60, title.center(60), "=" * 60]
    for k, v in metrics.items():
        if isinstance(v, list):
            v = "[" + ", ".join(f"{x:.3f}" for x in v) + "]"
            lines.append(f"  {k:<28} {v}")
        else:
            lines.append(f"  {k:<28} {v:.4f}")
    lines.append("=" * 60)
    return "\n".join(lines)
