"""
SYNTHETIC TWIN ACCURACY
Compare: Generated Twins vs Actual Dataset

This measures: How well does CausalTwin generate realistic synthetic patients?
"""

import torch
import numpy as np
import pandas as pd
from causaltwin import CausalTwin
from causaltwin.utils import create_synthetic_data
from scipy.stats import ks_2samp, pearsonr


def compute_distribution_accuracy(real_data, synthetic_data, variable_name):
    """
    Measure how close synthetic distribution matches real distribution
    Returns: accuracy % (100% = identical, 0% = completely different)
    """
    real = np.array(real_data).flatten()
    synth = np.array(synthetic_data).flatten()

    # Kolmogorov-Smirnov test (lower = more similar)
    ks_stat, p_value = ks_2samp(real, synth)

    # Convert KS stat to accuracy (0-1)
    accuracy = max(0, 1 - ks_stat)  # 0 = identical, 1 = completely different
    accuracy_pct = accuracy * 100

    return {
        'variable': variable_name,
        'real_mean': np.mean(real),
        'real_std': np.std(real),
        'synth_mean': np.mean(synth),
        'synth_std': np.std(synth),
        'ks_statistic': ks_stat,
        'p_value': p_value,
        'accuracy_percent': accuracy_pct,
    }


def main():
    print("\n" + "╔" + "═"*78 + "╗")
    print("║" + " SYNTHETIC TWIN ACCURACY EVALUATION ".center(78) + "║")
    print("╚" + "═"*78 + "╝\n")

    # ========================================================================
    # STEP 1: Create original synthetic data
    # ========================================================================
    print("STEP 1: Creating original synthetic dataset...")
    print("─"*80 + "\n")

    synthetic_data = create_synthetic_data(
        n_samples=150,
        n_timesteps=12,
        n_features=10,
        causal_effect=-0.5,
        seed=42
    )

    data = synthetic_data['data']
    print(f"✓ Original dataset shape: {data.shape}")
    print(f"  (150 patients × 12 months × 10 variables)\n")

    # ========================================================================
    # STEP 2: Train CausalTwin
    # ========================================================================
    print("STEP 2: Training CausalTwin on original data...")
    print("─"*80 + "\n")

    config = {
        'discovery_method': 'pc',
        'latent_dim': 3,
        'hidden_dim': 32,
        'lr': 1e-3,
        'epochs': 50,
        'batch_size': 16,
    }

    model = CausalTwin(config)
    model.fit(data)

    print("\n✓ CausalTwin trained\n")

    # ========================================================================
    # STEP 3: Generate synthetic twins
    # ========================================================================
    print("STEP 3: Generating synthetic twins...")
    print("─"*80 + "\n")

    n_patients_to_generate = 150
    generated_twins = []

    for i in range(n_patients_to_generate):
        if (i + 1) % 30 == 0:
            print(f"  Generating patient {i+1}/{n_patients_to_generate}...")

        # Take a real patient as starting point
        x_0 = data[i, 0, :-1]

        # Generate twin under natural policy (no intervention)
        twin = model.generate_digital_twin(
            x_0,
            policy_fn=lambda x, z, history=None: 0.5,  # Random treatment
            horizon=12,
            n_samples=1
        )

        # Extract trajectory
        trajectory = twin['trajectories'][0].cpu().numpy()  # (12, 10)
        generated_twins.append(trajectory)

    generated_twins = np.array(generated_twins)  # (150, 12, 10)
    print(f"\n✓ Generated {generated_twins.shape[0]} synthetic twins")
    print(f"  Shape: {generated_twins.shape}\n")

    # ========================================================================
    # STEP 4: Compare distributions
    # ========================================================================
    print("STEP 4: Comparing distributions...")
    print("─"*80 + "\n")

    results = []

    # Get variable names (only compare what was generated)
    n_synth_vars = generated_twins.shape[2]
    var_names = [f'X_{i}' for i in range(7)] + ['A_treatment', 'Y_outcome']
    var_names = var_names[:n_synth_vars]  # Only use available variables

    for var_idx, var_name in enumerate(var_names):
        if var_idx < data.shape[2]:
            real_vals = data[:, :, var_idx].flatten()
            synth_vals = generated_twins[:, :, var_idx].flatten()

        result = compute_distribution_accuracy(real_vals, synth_vals, var_name)
        results.append(result)

        print(f"{var_name:15s}")
        print(f"  Real:       mean={result['real_mean']:7.3f}, std={result['real_std']:6.3f}")
        print(f"  Synthetic:  mean={result['synth_mean']:7.3f}, std={result['synth_std']:6.3f}")
        print(f"  Accuracy:   {result['accuracy_percent']:6.1f}%")
        print()

    # ========================================================================
    # STEP 5: Save results to CSV
    # ========================================================================
    print("STEP 5: Saving results to CSV...")
    print("─"*80 + "\n")

    df_results = pd.DataFrame(results)
    df_results.to_csv('twin_accuracy_results.csv', index=False)
    print("✓ Saved: twin_accuracy_results.csv\n")

    # ========================================================================
    # STEP 6: Overall accuracy
    # ========================================================================
    print("STEP 6: Overall Accuracy Summary")
    print("─"*80 + "\n")

    overall_accuracy = df_results['accuracy_percent'].mean()
    min_accuracy = df_results['accuracy_percent'].min()
    max_accuracy = df_results['accuracy_percent'].max()

    print(f"OVERALL TWIN ACCURACY: {overall_accuracy:.1f}%")
    print(f"  ├─ Best variable:   {df_results.loc[df_results['accuracy_percent'].idxmax(), 'variable']} ({max_accuracy:.1f}%)")
    print(f"  └─ Worst variable:  {df_results.loc[df_results['accuracy_percent'].idxmin(), 'variable']} ({min_accuracy:.1f}%)")

    # Interpretation
    print(f"\n╔" + "═"*76 + "╗")
    print(f"║ WHAT THIS MEANS")
    print(f"╚" + "═"*76 + "╝\n")

    if overall_accuracy > 80:
        status = "✓✓ EXCELLENT"
        explanation = "Generated twins match real data extremely well!"
    elif overall_accuracy > 60:
        status = "✓ GOOD"
        explanation = "Generated twins reasonably match real data."
    elif overall_accuracy > 40:
        status = "△ FAIR"
        explanation = "Generated twins are somewhat similar to real data."
    else:
        status = "✗ POOR"
        explanation = "Generated twins don't match real data well."

    print(f"Status: {status}")
    print(f"Explanation: {explanation}")

    print(f"""
INTERPRETATION:

100% = Perfect match (synthetic twins identical to real data)
 80% = Very good match (minor differences)
 60% = Good match (some realistic variation)
 40% = Fair match (noticeable differences)
  0% = Complete mismatch (synthetic twins nothing like real data)

Your accuracy: {overall_accuracy:.1f}%

Why this matters:
  • If accuracy is HIGH (80%+):
    └─ CausalTwin successfully learned the data distribution
    └─ Generated twins are realistic and can be used for training ML models

  • If accuracy is MEDIUM (50-80%):
    └─ CausalTwin learned some patterns but misses some details
    └─ Still useful but not perfect

  • If accuracy is LOW (<50%):
    └─ CausalTwin didn't learn the distribution well
    └─ Needs better training / more data / hyperparameter tuning
""")

    # ========================================================================
    # STEP 7: Sample comparison
    # ========================================================================
    print("\n" + "─"*80)
    print("STEP 7: Sample Comparison (First Patient)")
    print("─"*80 + "\n")

    # Get first real patient
    real_patient = data[0].cpu().numpy()
    synth_patient = generated_twins[0]

    # Create DataFrame for display
    # Y_outcome is typically at index -2 in generated twins (after all X variables)
    df_patient = pd.DataFrame({
        'Month': range(12),
        'Real_X0': real_patient[:, 0],  # X_0
        'Synth_X0': synth_patient[:, 0],
        'Real_Y': real_patient[:, -3],  # Y_outcome
        'Synth_Y': synth_patient[:, -1] if synth_patient.shape[1] > 0 else np.nan,  # Y_outcome
    })

    print("Patient 0 Outcomes Over Time:")
    print(df_patient.to_string(index=False))

    print("\n\nKey Observations:")
    print("  • Real_Y and Synth_Y should follow similar patterns")
    print("  • Real_U and Synth_U should have similar values")
    print("  • If they track closely, CausalTwin is working!")

    print("\n" + "═"*80)
    print("✓ Evaluation complete!")
    print("═"*80 + "\n")


if __name__ == "__main__":
    main()
