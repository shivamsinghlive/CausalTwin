"""
Comprehensive evaluation with visualizations at each stage
"""

import torch
import numpy as np
import networkx as nx
from typing import Dict, Tuple, List
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt
from io import StringIO


class EvaluationDashboard:
    """Beautiful, comprehensive evaluation dashboard for each stage"""

    @staticmethod
    def create_bar_chart(values: List[float], labels: List[str], title: str, width: int = 50) -> str:
        """Create ASCII bar chart"""
        if not values or len(values) == 0:
            return "No data"

        max_val = max(values) if max(values) > 0 else 1
        chart = f"\n{title}\n" + "─" * (width + 20) + "\n"

        for label, val in zip(labels, values):
            bar_width = int((val / max_val) * width)
            bar = "█" * bar_width + "░" * (width - bar_width)
            pct = (val / max_val) * 100
            chart += f"{label:15} │{bar}│ {val:.2f} ({pct:.0f}%)\n"

        chart += "─" * (width + 20) + "\n"
        return chart

    @staticmethod
    def create_histogram(data: np.ndarray, title: str, bins: int = 10) -> str:
        """Create ASCII histogram"""
        hist, edges = np.histogram(data, bins=bins)
        chart = f"\n{title}\n" + "─" * 60 + "\n"

        max_count = max(hist) if len(hist) > 0 else 1

        for i, (count, start, end) in enumerate(zip(hist, edges[:-1], edges[1:])):
            bar = "█" * int((count / max_count) * 40)
            chart += f"[{start:6.2f}-{end:6.2f}] │{bar}│ n={int(count)}\n"

        chart += "─" * 60 + "\n"
        return chart

    @staticmethod
    def stage1_causal_discovery(dag_discovered: nx.DiGraph, dag_true: nx.DiGraph = None) -> str:
        """Evaluate Stage 1: Causal Discovery"""
        output = "\n" + "╔" + "═" * 78 + "╗\n"
        output += "║" + " STAGE 1: CAUSAL DISCOVERY EVALUATION ".center(78) + "║\n"
        output += "╚" + "═" * 78 + "╝\n"

        # Basic metrics
        n_edges_discovered = len(dag_discovered.edges)
        n_nodes = len(dag_discovered.nodes)

        output += f"\n📊 DISCOVERY METRICS\n"
        output += "─" * 80 + "\n"
        output += f"  Nodes discovered:       {n_nodes}\n"
        output += f"  Edges discovered:       {n_edges_discovered}\n"
        output += f"  Graph density:          {nx.density(dag_discovered):.3f}\n"
        output += f"  Is acyclic:             {'✓ Yes' if nx.is_directed_acyclic_graph(dag_discovered) else '✗ No'}\n"

        # Comparison with true DAG
        if dag_true is not None:
            n_edges_true = len(dag_true.edges)
            adj_pred = nx.to_numpy_array(dag_discovered, dtype=int)
            adj_true = nx.to_numpy_array(dag_true, dtype=int)

            # Calculate accuracy metrics
            tp = np.sum(np.logical_and(adj_pred == 1, adj_true == 1))  # True positives
            fp = np.sum(np.logical_and(adj_pred == 1, adj_true == 0))  # False positives
            fn = np.sum(np.logical_and(adj_pred == 0, adj_true == 1))  # False negatives
            tn = np.sum(np.logical_and(adj_pred == 0, adj_true == 0))  # True negatives

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0

            # SHD (Structural Hamming Distance)
            shd = np.sum(adj_pred != adj_true)
            shd_normalized = (shd / (n_nodes * (n_nodes - 1))) * 100

            output += f"\n🎯 ACCURACY METRICS (vs. Ground Truth)\n"
            output += "─" * 80 + "\n"
            output += f"  True edges:             {n_edges_true}\n"
            output += f"  Discovered edges:       {n_edges_discovered}\n"
            output += f"  True positives:         {int(tp)} ✓\n"
            output += f"  False positives:        {int(fp)} ✗\n"
            output += f"  False negatives:        {int(fn)} ✗\n"
            output += f"  \n"
            output += f"  Precision:              {precision:.3f} ({precision*100:.1f}%) - Of edges we found, how many were real?\n"
            output += f"  Recall:                 {recall:.3f} ({recall*100:.1f}%) - Of real edges, how many did we find?\n"
            output += f"  F1 Score:               {f1:.3f} ({f1*100:.1f}%) - Overall accuracy\n"
            output += f"  Accuracy:               {accuracy:.3f} ({accuracy*100:.1f}%)\n"
            output += f"  \n"
            output += f"  Structural Hamming Distance (SHD): {int(shd)} errors ({shd_normalized:.1f}%)\n"

            # Interpretation
            if f1 > 0.8:
                status = "✓✓ EXCELLENT"
            elif f1 > 0.6:
                status = "✓ GOOD"
            elif f1 > 0.4:
                status = "△ FAIR"
            else:
                status = "✗ POOR - needs improvement"

            output += f"\n  Status: {status}\n"

        output += "\n" + "─" * 80 + "\n"
        return output

    @staticmethod
    def stage2_latent_inference(vae_loss_history: List[float]) -> str:
        """Evaluate Stage 2: Latent Confounder Inference"""
        output = "\n" + "╔" + "═" * 78 + "╗\n"
        output += "║" + " STAGE 2: LATENT CONFOUNDER INFERENCE EVALUATION ".center(78) + "║\n"
        output += "╚" + "═" * 78 + "╝\n"

        if len(vae_loss_history) == 0:
            return output + "No training data\n"

        # Loss metrics
        initial_loss = vae_loss_history[0]
        final_loss = vae_loss_history[-1]
        min_loss = min(vae_loss_history)
        loss_reduction = ((initial_loss - final_loss) / initial_loss) * 100

        # Convergence analysis
        last_10_pct_loss = np.mean(vae_loss_history[int(-len(vae_loss_history)*0.1):])
        convergence_stable = abs(last_10_pct_loss - final_loss) / final_loss < 0.05

        output += f"\n📊 TRAINING METRICS\n"
        output += "─" * 80 + "\n"
        output += f"  Initial loss:           {initial_loss:.4f}\n"
        output += f"  Final loss:             {final_loss:.4f}\n"
        output += f"  Best loss achieved:     {min_loss:.4f}\n"
        output += f"  Loss reduction:         {loss_reduction:.1f}% ✓\n"
        output += f"  Training epochs:        {len(vae_loss_history)}\n"
        output += f"  Convergence stable:     {'✓ Yes' if convergence_stable else '△ Not yet'}\n"

        # Visualize loss curve
        output += "\n📈 LOSS TRAJECTORY\n"
        output += "─" * 80 + "\n"

        # Normalize losses for display
        losses_norm = (np.array(vae_loss_history) - min_loss) / (initial_loss - min_loss)
        chart_height = 15
        for level in range(chart_height, 0, -1):
            threshold = level / chart_height
            line = "│ "
            for loss_val in losses_norm:
                if loss_val >= threshold:
                    line += "█ "
                else:
                    line += "  "
            output += line + "\n"

        output += "└" + "─" * (len(vae_loss_history) * 2 - 2) + "\n"
        output += f"  {0:.1f}% reduction" + " " * (len(vae_loss_history) * 2 - 20) + f"{100:.1f}% reduction\n"

        # Quality interpretation
        if loss_reduction > 70:
            status = "✓✓ EXCELLENT CONVERGENCE"
        elif loss_reduction > 50:
            status = "✓ GOOD CONVERGENCE"
        elif loss_reduction > 30:
            status = "△ MODERATE CONVERGENCE"
        else:
            status = "✗ POOR CONVERGENCE - model may not be learning"

        output += f"\n  Status: {status}\n"
        output += "\n" + "─" * 80 + "\n"
        return output

    @staticmethod
    def stage3_scm_training(scm_loss_history: List[float]) -> str:
        """Evaluate Stage 3: SCM Training"""
        output = "\n" + "╔" + "═" * 78 + "╗\n"
        output += "║" + " STAGE 3: STRUCTURAL CAUSAL MODEL TRAINING ".center(78) + "║\n"
        output += "╚" + "═" * 78 + "╝\n"

        if len(scm_loss_history) == 0:
            return output + "No training data\n"

        initial_loss = scm_loss_history[0]
        final_loss = scm_loss_history[-1]
        min_loss = min(scm_loss_history)
        loss_reduction = ((initial_loss - final_loss) / initial_loss) * 100

        # Check for divergence
        max_loss = max(scm_loss_history)
        diverged = max_loss > initial_loss * 1.5

        output += f"\n📊 TRAINING METRICS\n"
        output += "─" * 80 + "\n"
        output += f"  Initial loss:           {initial_loss:.4f}\n"
        output += f"  Final loss:             {final_loss:.4f}\n"
        output += f"  Best loss achieved:     {min_loss:.4f}\n"
        output += f"  Loss reduction:         {loss_reduction:.1f}% ✓\n"
        output += f"  Training epochs:        {len(scm_loss_history)}\n"
        output += f"  Diverged at any point:  {'✗ Yes - unstable training' if diverged else '✓ No - stable'}\n"

        # Loss curve visualization
        output += "\n📈 LOSS TRAJECTORY\n"
        output += "─" * 80 + "\n"

        losses_norm = (np.array(scm_loss_history) - min_loss) / (max(scm_loss_history) - min_loss + 1e-6)
        chart_height = 15
        for level in range(chart_height, 0, -1):
            threshold = level / chart_height
            line = "│ "
            for loss_val in losses_norm:
                if loss_val >= threshold:
                    line += "█ "
                else:
                    line += "  "
            output += line + "\n"

        output += "└" + "─" * (len(scm_loss_history) * 2 - 2) + "\n"

        # Quality check
        if loss_reduction > 70 and not diverged:
            status = "✓✓ EXCELLENT - Good learning, stable"
        elif loss_reduction > 50 and not diverged:
            status = "✓ GOOD - Acceptable learning"
        elif not diverged:
            status = "△ FAIR - Slow convergence"
        else:
            status = "✗ POOR - Training unstable"

        output += f"\n  Status: {status}\n"
        output += "\n" + "─" * 80 + "\n"
        return output

    @staticmethod
    def stage4_counterfactual_quality(
        trajectories_a1: np.ndarray,
        trajectories_a0: np.ndarray,
        ite_estimates: np.ndarray = None,
        ite_true: np.ndarray = None
    ) -> str:
        """Evaluate Stage 4: Counterfactual Generation Quality"""
        output = "\n" + "╔" + "═" * 78 + "╗\n"
        output += "║" + " STAGE 4: COUNTERFACTUAL GENERATION QUALITY ".center(78) + "║\n"
        output += "╚" + "═" * 78 + "╝\n"

        traj_a1 = np.array(trajectories_a1).flatten()
        traj_a0 = np.array(trajectories_a0).flatten()

        n_samples = len(traj_a1)
        mean_a1 = np.mean(traj_a1)
        mean_a0 = np.mean(traj_a0)
        std_a1 = np.std(traj_a1)
        std_a0 = np.std(traj_a0)

        # Treatment effect
        estimated_ate = mean_a1 - mean_a0

        output += f"\n📊 TRAJECTORY STATISTICS\n"
        output += "─" * 80 + "\n"
        output += f"  Samples generated:      {n_samples}\n"
        output += f"  \n"
        output += f"  Treatment (A=1):\n"
        output += f"    Mean outcome:         {mean_a1:.4f}\n"
        output += f"    Std deviation:        {std_a1:.4f}\n"
        output += f"    Range:                [{np.min(traj_a1):.4f}, {np.max(traj_a1):.4f}]\n"
        output += f"  \n"
        output += f"  Control (A=0):\n"
        output += f"    Mean outcome:         {mean_a0:.4f}\n"
        output += f"    Std deviation:        {std_a0:.4f}\n"
        output += f"    Range:                [{np.min(traj_a0):.4f}, {np.max(traj_a0):.4f}]\n"
        output += f"  \n"
        output += f"  Average Treatment Effect (ATE):\n"
        output += f"    Estimated ATE:        {estimated_ate:.4f}\n"

        # Compare with true ATE if available
        if ite_true is not None and len(ite_true) > 0:
            true_ate = np.mean(ite_true)
            ate_error = abs(estimated_ate - true_ate)
            ate_error_pct = (ate_error / abs(true_ate)) * 100 if true_ate != 0 else 0

            output += f"    True ATE:             {true_ate:.4f}\n"
            output += f"    Error:                {ate_error:.4f} ({ate_error_pct:.1f}%)\n"

        # ITE estimation quality
        if ite_estimates is not None and ite_true is not None:
            ite_est = np.array(ite_estimates).flatten()
            ite_t = np.array(ite_true).flatten()

            rmse = np.sqrt(np.mean((ite_est - ite_t) ** 2))
            mae = np.mean(np.abs(ite_est - ite_t))
            correlation = np.corrcoef(ite_est, ite_t)[0, 1] if len(ite_est) > 1 else 0

            output += f"\n  Individual Treatment Effects (ITE):\n"
            output += f"    RMSE:                 {rmse:.4f}\n"
            output += f"    MAE:                  {mae:.4f}\n"
            output += f"    Correlation:         {correlation:.3f} (max: 1.0)\n"

            if correlation > 0.8:
                status = "✓✓ EXCELLENT - Strong correlation with truth"
            elif correlation > 0.6:
                status = "✓ GOOD"
            elif correlation > 0.4:
                status = "△ FAIR"
            else:
                status = "✗ POOR - Weak correlation"

            output += f"    Status: {status}\n"

        output += "\n" + "─" * 80 + "\n"
        return output


def print_full_evaluation_report(
    model,
    data: torch.Tensor,
    true_dag: nx.DiGraph = None,
    true_ite: np.ndarray = None
) -> None:
    """
    Print comprehensive evaluation report for all stages
    """

    dashboard = EvaluationDashboard()

    # STAGE 1: Causal Discovery
    print(dashboard.stage1_causal_discovery(model.dag, true_dag))

    # STAGE 2: Latent Inference
    print(dashboard.stage2_latent_inference(model.training_history.get('vae', [])))

    # STAGE 3: SCM Training
    print(dashboard.stage3_scm_training(model.training_history.get('scm', [])))

    # STAGE 4: Counterfactual Quality
    if true_ite is not None:
        # Generate sample twins for evaluation
        x_0 = data[0, 0, :-1]
        try:
            twins_a1 = model.generate_digital_twin(
                x_0,
                policy=lambda x, z, h: 1.0,
                horizon=6,
                n_samples=20
            )
            twins_a0 = model.generate_digital_twin(
                x_0,
                policy=lambda x, z, h: 0.0,
                horizon=6,
                n_samples=20
            )

            ite_est = (
                twins_a1['mean_trajectory'][-1, -1] -
                twins_a0['mean_trajectory'][-1, -1]
            ).cpu().numpy()

            print(
                dashboard.stage4_counterfactual_quality(
                    twins_a1['trajectories'][:, -1, -1].cpu().numpy(),
                    twins_a0['trajectories'][:, -1, -1].cpu().numpy(),
                    [ite_est],
                    [true_ite[0]]
                )
            )
        except Exception as e:
            print(f"Could not generate Stage 4 evaluation: {str(e)}")


# Export guide
EVALUATION_GUIDE = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                     CAUSALTWIN EVALUATION GUIDE                             ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║ STAGE 1: CAUSAL DISCOVERY                                                   ║
║   ├─ Precision: % of discovered edges that are real                         ║
║   ├─ Recall: % of real edges that we found                                  ║
║   ├─ F1 Score: Overall accuracy (0-1, higher better)                        ║
║   └─ Target: F1 > 0.8 is excellent                                          ║
║                                                                              ║
║ STAGE 2: LATENT INFERENCE (VAE)                                             ║
║   ├─ Loss Reduction: % decrease from start to end                           ║
║   ├─ Convergence: Does loss stabilize?                                      ║
║   └─ Target: Loss reduction > 70% is excellent                              ║
║                                                                              ║
║ STAGE 3: SCM TRAINING                                                       ║
║   ├─ Loss Reduction: How well does model learn trajectories?                ║
║   ├─ Stability: Does loss ever spike/diverge?                               ║
║   └─ Target: Loss reduction > 70%, no divergence                            ║
║                                                                              ║
║ STAGE 4: COUNTERFACTUAL GENERATION                                          ║
║   ├─ ATE Accuracy: How close to true treatment effect?                      ║
║   ├─ ITE Correlation: Does estimated effect match true effect?              ║
║   └─ Target: Correlation > 0.8 is excellent                                 ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""
