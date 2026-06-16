"""
Quick Start Example: Using CausalTwin

This script demonstrates:
1. Generate synthetic data with known causal structure
2. Train CausalTwin on synthetic data
3. Generate digital twins
4. Estimate treatment effects
"""

import torch
import numpy as np
from causaltwin import CausalTwin
from causaltwin.utils import create_synthetic_data, structural_hamming_distance


def main():
    print("\n" + "="*70)
    print("CAUSALTWIN QUICK START EXAMPLE")
    print("="*70)

    # ========================================================================
    # STEP 0: Generate synthetic data
    # ========================================================================
    print("\n[STEP 0] Generating synthetic data with ground truth causal structure...")

    synthetic_data = create_synthetic_data(
        n_samples=100,  # 100 patients
        n_timesteps=12,  # 12 months follow-up
        n_features=10,  # 10 variables
        causal_effect=-0.5,  # Treatment reduces outcome by 0.5
        confounding_strength=0.8,  # Strong confounding
        seed=42
    )

    data = synthetic_data['data']
    true_dag = synthetic_data['true_dag']
    true_ite = synthetic_data['true_ite']
    true_ate = synthetic_data['true_ate']

    print(f"✓ Generated {data.shape[0]} trajectories")
    print(f"  Shape: (n_patients={data.shape[0]}, n_timesteps={data.shape[1]}, n_features={data.shape[2]})")
    print(f"  True causal effect: {true_ate:.3f}")

    # ========================================================================
    # STEP 1: Initialize CausalTwin
    # ========================================================================
    print("\n[STEP 1] Initializing CausalTwin framework...")

    config = {
        'discovery_method': 'pc',  # Constraint-based causal discovery
        'significance_level': 0.05,
        'latent_dim': 3,  # Dimension of latent confounder space
        'hidden_dim': 32,  # Neural network hidden dimension
        'lr': 1e-3,
        'epochs': 50,
        'batch_size': 16,
    }

    model = CausalTwin(config)
    print("✓ CausalTwin initialized")

    # ========================================================================
    # STEP 2: Train CausalTwin
    # ========================================================================
    print("\n[STEP 2] Training CausalTwin on synthetic data...")
    print("This runs all 4 stages:")
    print("  1. Causal Discovery")
    print("  2. Latent Confounder Inference")
    print("  3. SCM Training")
    print("  4. Sampling Initialization\n")

    model.fit(data)

    # ========================================================================
    # STEP 3: Evaluate Causal Discovery
    # ========================================================================
    print("\n[STEP 3] Evaluating causal discovery...")

    discovered_dag = model.dag
    shd = structural_hamming_distance(discovered_dag, true_dag)
    n_discovered_edges = len(discovered_dag.edges)
    n_true_edges = len(true_dag.edges)

    print(f"Structural Hamming Distance: {shd}")
    print(f"Discovered edges: {n_discovered_edges} / True edges: {n_true_edges}")

    if shd <= 3:
        print("✓ Good causal discovery! (SHD ≤ 3)")
    else:
        print("⚠ Causal discovery needs refinement (SHD > 3)")

    # ========================================================================
    # STEP 4: Generate Digital Twins
    # ========================================================================
    print("\n[STEP 4] Generating counterfactual digital twins...")

    # Use first patient as example - use first timepoint from data
    x_0 = data[0, 0, :].clone()  # Full state (X, A, Y, U)

    # Define treatment policies
    def policy_give_treatment(x, z, history):
        """Always give treatment"""
        return 1.0

    def policy_no_treatment(x, z, history):
        """Never give treatment"""
        return 0.0

    # For sampling, use X, A, Y features (indices 0-8) + dummy for U
    x_0_for_sampling = x_0[:9]  # Exclude latent U

    # Generate twins under both policies
    print("  Generating twins under treatment (A=1)...")
    twins_a1 = model.generate_digital_twin(x_0_for_sampling, policy_give_treatment, horizon=6, n_samples=50)

    print("  Generating twins under control (A=0)...")
    twins_a0 = model.generate_digital_twin(x_0_for_sampling, policy_no_treatment, horizon=6, n_samples=50)

    # ========================================================================
    # STEP 5: Estimate Treatment Effects
    # ========================================================================
    print("\n[STEP 5] Estimating treatment effects...")

    # Individual Treatment Effect (ITE)
    y_a1 = twins_a1['mean_trajectory'][-1, -1]  # Final outcome under treatment
    y_a0 = twins_a0['mean_trajectory'][-1, -1]  # Final outcome under control
    ite_estimate = y_a1 - y_a0

    print(f"Individual Treatment Effect (ITE):")
    print(f"  Estimated: {ite_estimate:.4f}")
    print(f"  True (from synthetic data): {true_ite[0]:.4f}")
    print(f"  Error: {abs(ite_estimate.item() - true_ite[0]):.4f}")

    # Uncertainty bounds
    y_a1_low = twins_a1['percentile_5'][-1, -1]
    y_a1_high = twins_a1['percentile_95'][-1, -1]
    print(f"\n95% Prediction interval under treatment:")
    print(f"  [{y_a1_low:.4f}, {y_a1_high:.4f}]")

    # ========================================================================
    # STEP 6: Counterfactual Comparison
    # ========================================================================
    print("\n[STEP 6] Counterfactual comparison...")

    comparison = model.counterfactual_comparison(
        x_0, policy_give_treatment, policy_no_treatment, horizon=12, n_samples=100
    )

    effect = comparison['treatment_effect']
    print(f"Treatment effect on outcomes:")
    print(f"  Effect on final outcome: {effect[-1, -1].item():.4f}")
    if comparison['effect_uncertainty'] is not None:
        print(f"  Uncertainty: ±{comparison['effect_uncertainty'][-1, -1]:.4f}")

    # ========================================================================
    # SUMMARY
    # ========================================================================
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"✓ CausalTwin successfully trained and evaluated!")
    print(f"\nKey Metrics:")
    print(f"  - Causal Discovery SHD: {shd}")
    print(f"  - ITE Estimation Error: {abs(ite_estimate.item() - true_ite[0]):.4f}")
    print(f"  - Generated {len(twins_a1['trajectories'])} counterfactual twins")
    print(f"\nNext steps:")
    print(f"  1. Try different hyperparameters in config")
    print(f"  2. Evaluate on real MIMIC-IV data")
    print(f"  3. Run ablation studies")
    print(f"  4. Compare against baselines (TWIN, DML, CausalForest)")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
