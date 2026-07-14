"""Unified evaluation suite: causal-validity + generative-quality metrics.

This is the framework half of the paper's contribution: one suite that scores a
synthetic-data generator on BOTH the generative-quality axis (fidelity, utility,
privacy, diversity, calibration, fairness, explainability) AND the causal-validity
axis (PEHE/ATE, counterfactual, trajectory DTW, uncertainty CRPS/PICP).
"""

from . import causal, generative, trajectory, uncertainty
from .report import evaluate_causal, evaluate_generative, format_report

__all__ = [
    "causal",
    "generative",
    "trajectory",
    "uncertainty",
    "evaluate_causal",
    "evaluate_generative",
    "format_report",
]
