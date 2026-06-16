"""
Easy-to-understand metrics for evaluating CausalTwin
"""

import torch
import numpy as np
import networkx as nx
from typing import Dict, Tuple


class CausalTwinMetrics:
    """Simple metrics dashboard for CausalTwin evaluation"""

    @staticmethod
    def structural_hamming_distance(dag_pred: nx.DiGraph, dag_true: nx.DiGraph) -> Dict:
        """
        How many edges are wrong in causal discovery?

        Returns: {
            'shd': 0-100 (0 = perfect, 100 = completely wrong),
            'interpretation': 'Excellent' / 'Good' / 'Poor'
        }
        """
        if set(dag_pred.nodes) != set(dag_true.nodes):
            raise ValueError("DAGs must have same nodes")

        # Count errors
        adj_pred = nx.to_numpy_array(dag_pred, dtype=int)
        adj_true = nx.to_numpy_array(dag_true, dtype=int)

        n_nodes = len(dag_pred)
        max_edges = n_nodes * (n_nodes - 1)  # Maximum possible edges in DAG

        # Count differences
        differences = np.sum(adj_pred != adj_true)

        # Normalize to 0-100
        shd_score = (differences / max_edges) * 100

        # Interpret
        if shd_score < 10:
            interpretation = "Excellent ✓"
        elif shd_score < 30:
            interpretation = "Good"
        elif shd_score < 50:
            interpretation = "Fair"
        else:
            interpretation = "Poor - needs improvement"

        return {
            'shd_score': round(shd_score, 1),
            'interpretation': interpretation,
            'explanation': f"Got {100-shd_score:.0f}% of causal structure correct"
        }

    @staticmethod
    def ite_estimation_error(
        ite_predicted: np.ndarray,
        ite_true: np.ndarray
    ) -> Dict:
        """
        How accurate are individual treatment effect estimates?

        Returns: {
            'rmse': Root mean squared error (lower is better),
            'mae': Mean absolute error (lower is better),
            'r_squared': R² score (higher is better, max 1.0),
            'interpretation': 'Excellent' / 'Good' / etc.
        }
        """
        ite_pred = np.array(ite_predicted).flatten()
        ite_true = np.array(ite_true).flatten()

        # Calculate metrics
        rmse = np.sqrt(np.mean((ite_pred - ite_true) ** 2))
        mae = np.mean(np.abs(ite_pred - ite_true))

        # R² score (0-1, higher is better)
        ss_res = np.sum((ite_true - ite_pred) ** 2)
        ss_tot = np.sum((ite_true - np.mean(ite_true)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        r_squared = max(0, r_squared)  # Clamp to 0

        # Interpretation
        if r_squared > 0.8:
            interpretation = "Excellent ✓✓"
        elif r_squared > 0.6:
            interpretation = "Good ✓"
        elif r_squared > 0.4:
            interpretation = "Fair"
        else:
            interpretation = "Poor"

        return {
            'rmse': round(rmse, 4),
            'mae': round(mae, 4),
            'r_squared': round(r_squared, 3),
            'interpretation': interpretation,
            'explanation': f"Explains {r_squared*100:.0f}% of treatment effect variation"
        }

    @staticmethod
    def confounding_bias(
        ate_observational: float,
        ate_causal: float,
        ate_true: float = None
    ) -> Dict:
        """
        How much does confounding bias observational estimates?

        Returns: {
            'naive_bias': How wrong observational estimate is,
            'causal_bias': How wrong causal estimate is,
            'bias_reduction': Percentage improvement from causal adjustment,
            'interpretation': 'Good' / 'Poor' etc.
        }
        """
        naive_bias = abs(ate_observational - ate_true) if ate_true else None
        causal_bias = abs(ate_causal - ate_true) if ate_true else None

        if naive_bias is not None and causal_bias is not None:
            # How much did causal method improve?
            bias_reduction = (naive_bias - causal_bias) / naive_bias * 100 if naive_bias > 0 else 0
            bias_reduction = max(0, bias_reduction)  # Can't reduce bias below 0%
        else:
            bias_reduction = None

        if bias_reduction is not None:
            if bias_reduction > 80:
                interpretation = "Excellent ✓✓"
            elif bias_reduction > 50:
                interpretation = "Good ✓"
            elif bias_reduction > 20:
                interpretation = "Modest"
            else:
                interpretation = "Minimal improvement"
        else:
            interpretation = "Unknown (need true ATE)"

        return {
            'naive_bias': round(naive_bias, 4) if naive_bias else None,
            'causal_bias': round(causal_bias, 4) if causal_bias else None,
            'bias_reduction_percent': round(bias_reduction, 1) if bias_reduction else None,
            'interpretation': interpretation,
            'explanation': f"Causal method reduced bias by {bias_reduction:.0f}%" if bias_reduction else "Need ground truth"
        }

    @staticmethod
    def distribution_match(
        dist_real: np.ndarray,
        dist_synthetic: np.ndarray
    ) -> Dict:
        """
        Do synthetic outcomes match real outcomes?

        Returns: {
            'mean_error': Difference in average outcome (lower is better),
            'std_error': Difference in outcome variability (lower is better),
            'interpretation': 'Perfect' / 'Good' / etc.
        }
        """
        real = np.array(dist_real).flatten()
        synth = np.array(dist_synthetic).flatten()

        mean_real = np.mean(real)
        mean_synth = np.mean(synth)
        std_real = np.std(real)
        std_synth = np.std(synth)

        mean_error = abs(mean_synth - mean_real)
        std_error = abs(std_synth - std_real)

        # Interpret (in terms of % difference)
        mean_error_pct = (mean_error / abs(mean_real)) * 100 if mean_real != 0 else mean_error * 100

        if mean_error_pct < 5:
            interpretation = "Excellent ✓✓"
        elif mean_error_pct < 15:
            interpretation = "Good ✓"
        elif mean_error_pct < 30:
            interpretation = "Fair"
        else:
            interpretation = "Poor"

        return {
            'mean_difference': round(mean_error, 4),
            'std_difference': round(std_error, 4),
            'mean_error_percent': round(mean_error_pct, 1),
            'interpretation': interpretation,
            'explanation': f"Synthetic mean is {mean_error_pct:.0f}% off from real"
        }

    @staticmethod
    def uncertainty_calibration(
        y_pred: np.ndarray,
        y_true: np.ndarray,
        y_std: np.ndarray,
        confidence_level: float = 0.95
    ) -> Dict:
        """
        Are uncertainty estimates correct?

        At 95% confidence, approximately 95% of true values should fall
        in the predicted interval.

        Returns: {
            'coverage': % of true values in prediction interval (target: ~95%),
            'error': How far from target (lower is better),
            'interpretation': 'Perfect' / 'Good' / etc.
        }
        """
        y_p = np.array(y_pred).flatten()
        y_t = np.array(y_true).flatten()
        y_s = np.array(y_std).flatten()

        # Calculate z-score for confidence level
        from scipy.stats import norm
        z = norm.ppf((1 + confidence_level) / 2)

        # Prediction interval
        lower = y_p - z * y_s
        upper = y_p + z * y_s

        # Check how many true values fall in interval
        in_interval = np.sum((y_t >= lower) & (y_t <= upper))
        coverage = (in_interval / len(y_t)) * 100

        # Error from target
        target = confidence_level * 100
        error = abs(coverage - target)

        if error < 5:
            interpretation = "Excellent ✓✓"
        elif error < 10:
            interpretation = "Good ✓"
        elif error < 20:
            interpretation = "Fair"
        else:
            interpretation = "Poor - intervals too narrow/wide"

        return {
            'coverage_percent': round(coverage, 1),
            'target_percent': round(target, 1),
            'calibration_error': round(error, 1),
            'interpretation': interpretation,
            'explanation': f"{coverage:.0f}% of true values in 95% interval (target: {target:.0f}%)"
        }

    @staticmethod
    def downstream_ml_utility(
        auc_trained_on_synthetic: float,
        auc_trained_on_real: float
    ) -> Dict:
        """
        When trained on synthetic data, how well does ML model work on real data?

        Returns: {
            'utility_ratio': Synthetic AUC / Real AUC (target: > 0.85),
            'utility_percent': As percentage (target: > 85%),
            'interpretation': 'Good' / 'Poor' etc.
        }
        """
        ratio = auc_trained_on_synthetic / auc_trained_on_real
        ratio_pct = ratio * 100

        if ratio > 0.95:
            interpretation = "Excellent ✓✓"
        elif ratio > 0.85:
            interpretation = "Good ✓"
        elif ratio > 0.75:
            interpretation = "Fair"
        else:
            interpretation = "Poor - synthetic data not useful"

        return {
            'utility_ratio': round(ratio, 3),
            'utility_percent': round(ratio_pct, 1),
            'interpretation': interpretation,
            'explanation': f"ML model trained on synthetic data achieves {ratio_pct:.0f}% of real-trained performance"
        }

    @staticmethod
    def trajectory_quality(
        synthetic_trajectory: np.ndarray,
        real_trajectory: np.ndarray
    ) -> Dict:
        """
        Do generated patient trajectories look realistic?

        Compares:
        - Temporal smoothness (how much does outcome jump around?)
        - Trend direction (does it generally go up/down like real data?)

        Returns: {
            'smoothness': 0-1 (1 = very smooth like real data),
            'trend_match': 0-1 (1 = matches real trend direction),
            'interpretation': 'Realistic' / 'Unrealistic'
        }
        """
        syn = np.array(synthetic_trajectory).flatten()
        real = np.array(real_trajectory).flatten()

        # Smoothness: compare consecutive differences
        if len(syn) > 1:
            syn_diffs = np.abs(np.diff(syn))
            real_diffs = np.abs(np.diff(real))

            smoothness = 1 - min(abs(np.mean(syn_diffs) - np.mean(real_diffs)) / (np.mean(real_diffs) + 1e-6), 1)
        else:
            smoothness = 0.5

        # Trend: do they move in same direction overall?
        syn_trend = syn[-1] - syn[0]
        real_trend = real[-1] - real[0]

        if (syn_trend * real_trend) > 0:  # Same sign
            trend_match = 1.0
        else:
            trend_match = 0.0

        avg_quality = (smoothness + trend_match) / 2

        if avg_quality > 0.8:
            interpretation = "Realistic ✓✓"
        elif avg_quality > 0.6:
            interpretation = "Reasonably realistic ✓"
        elif avg_quality > 0.4:
            interpretation = "Somewhat realistic"
        else:
            interpretation = "Unrealistic"

        return {
            'smoothness': round(smoothness, 3),
            'trend_match': round(trend_match, 3),
            'overall_quality': round(avg_quality, 3),
            'interpretation': interpretation,
            'explanation': f"Trajectory realism: {avg_quality*100:.0f}%"
        }


def print_metrics_dashboard(metrics_dict: Dict[str, Dict]) -> None:
    """
    Pretty print all metrics in an easy-to-read dashboard

    Usage:
        metrics = {
            'Causal Discovery': CausalTwinMetrics.structural_hamming_distance(...),
            'ITE Estimation': CausalTwinMetrics.ite_estimation_error(...),
            ...
        }
        print_metrics_dashboard(metrics)
    """
    print("\n" + "="*70)
    print("CAUSALTWIN METRICS DASHBOARD".center(70))
    print("="*70)

    for metric_name, metric_result in metrics_dict.items():
        print(f"\n📊 {metric_name}")
        print("-" * 70)

        for key, value in metric_result.items():
            if key == 'interpretation':
                print(f"   Status: {value}")
            elif key == 'explanation':
                print(f"   → {value}")
            elif isinstance(value, float):
                print(f"   {key.replace('_', ' ').title()}: {value}")
            elif value is not None:
                print(f"   {key.replace('_', ' ').title()}: {value}")

    print("\n" + "="*70)
    print("✓ Metrics calculation complete".center(70))
    print("="*70 + "\n")


# Quick reference guide
METRICS_GUIDE = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                       CAUSALTWIN METRICS GUIDE                              ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║ 1. CAUSAL DISCOVERY (Did we find the right causal structure?)               ║
║    ├─ SHD Score: 0-100 (0=perfect, 100=completely wrong)                   ║
║    └─ Target: < 10 = Excellent                                             ║
║                                                                              ║
║ 2. ITE ESTIMATION (How accurate are treatment effect estimates?)            ║
║    ├─ R² Score: 0-1 (higher is better)                                     ║
║    ├─ RMSE: Lower is better                                                ║
║    └─ Target: R² > 0.8 = Excellent                                         ║
║                                                                              ║
║ 3. CONFOUNDING BIAS (Did we remove confounding?)                           ║
║    ├─ Bias Reduction: 0-100% (higher is better)                            ║
║    └─ Target: > 80% = Excellent                                            ║
║                                                                              ║
║ 4. DISTRIBUTION MATCH (Do synthetic outcomes match real?)                   ║
║    ├─ Mean Error %: Percentage difference (lower is better)                ║
║    └─ Target: < 5% = Excellent                                             ║
║                                                                              ║
║ 5. UNCERTAINTY CALIBRATION (Are confidence intervals correct?)              ║
║    ├─ Coverage %: Should be ~95% at 95% confidence                         ║
║    └─ Target: 90-100% = Good                                               ║
║                                                                              ║
║ 6. DOWNSTREAM ML UTILITY (Does synthetic data train good models?)           ║
║    ├─ Utility %: % of real-trained model performance                       ║
║    └─ Target: > 85% = Good                                                 ║
║                                                                              ║
║ 7. TRAJECTORY QUALITY (Do generated trajectories look realistic?)           ║
║    ├─ Quality Score: 0-1 (higher is better)                                ║
║    └─ Target: > 0.8 = Realistic                                            ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""
