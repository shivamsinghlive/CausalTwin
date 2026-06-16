"""
Generate and Save Synthetic Data to CSV Files
So you can see and inspect the actual data
"""

from causaltwin.utils import create_and_save_synthetic_data
import os

# Create synthetic data and save to CSV
print("Creating synthetic data and saving to CSV files...\n")

synthetic_data = create_and_save_synthetic_data(
    n_samples=100,
    n_timesteps=12,
    n_features=10,
    causal_effect=-0.5,
    confounding_strength=0.8,
    seed=42,
    save_path="./synthetic_data"  # ← CSV files will be saved here
)

print("\n" + "="*80)
print("CSV FILES CREATED!")
print("="*80)

# List the files
csv_dir = "./synthetic_data"
if os.path.exists(csv_dir):
    files = os.listdir(csv_dir)
    print(f"\nLocation: {os.path.abspath(csv_dir)}")
    print(f"\nFiles created:")
    for f in sorted(files):
        path = os.path.join(csv_dir, f)
        size = os.path.getsize(path)
        print(f"  ✓ {f} ({size:,} bytes)")

print("\n" + "─"*80)
print("WHAT EACH FILE CONTAINS:")
print("─"*80)

print("""
1. synthetic_data_full.csv
   └─ Complete dataset with all rows
   └─ Columns: patient_id, timestep, X_0...X_6, A_treatment, Y_outcome, U_hidden
   └─ Format: Long format (1 row = 1 patient × 1 timestep)
   └─ Size: 100 patients × 12 timesteps = 1,200 rows

   Example:
   | patient_id | timestep | X_0 | X_1 | ... | A_treatment | Y_outcome | U_hidden |
   |    0       |    0     | 0.5 | -0.2| ... |      1      |   -0.34   |   0.78   |
   |    0       |    1     | 0.6 | -0.1| ... |      0      |   -0.12   |   0.61   |

2. synthetic_data_summary.csv
   └─ Summary statistics for all variables
   └─ Columns: Metric, Value, Description
   └─ Shows: Mean, std dev, counts, ground truth

   Example:
   | Metric              | Value | Description                    |
   | N Patients          | 100   | Number of patients            |
   | True Causal Effect  | -0.5  | TRUE treatment effect         |
   | X_0_mean            | -0.1  | Mean of patient covariate X_0 |
   | A_treatment_mean    | 0.42  | % of patients who got treatment|

3. synthetic_data_ground_truth.csv
   └─ True causal structure that CausalTwin should find
   └─ Columns: From, To, Type, Description

   Example:
   | From      | To          | Type       | Description                      |
   | U_hidden  | X_0         | Confounding| Hidden severity affects X        |
   | U_hidden  | A_treatment | Confounding| Hidden severity affects treatment|
   | A_treatment| Y_outcome  | Causal     | TREATMENT EFFECT (main interest) |
""")

print("\n" + "─"*80)
print("INSPECT THE DATA:")
print("─"*80)
print("""
You can now open these CSV files in:
  • Excel: Open /Users/shrivarshininarayanan/med/synthetic_data/*.csv
  • Python: pd.read_csv('synthetic_data/synthetic_data_full.csv')
  • Terminal: head -20 synthetic_data/synthetic_data_full.csv

WHAT TO LOOK FOR:

1. Look at U_hidden column
   └─ This is the unmeasured confounder (what doctors can't see)
   └─ Should range roughly from -3 to +3

2. Look at A_treatment column
   └─ Binary (0 or 1)
   └─ Sicker patients (high U) get treatment more often
   └─ This is CONFOUNDING: severity affects treatment choice!

3. Look at Y_outcome column
   └─ Should be lower when A_treatment=1 (treatment helps)
   └─ This is the CAUSAL EFFECT we're trying to estimate

4. Look at correlation between U and A
   └─ Should be positive (high U → high P(A=1))
   └─ This confirms confounding is present

5. Look at correlation between U and Y
   └─ Should be positive (high U → high Y)
   └─ This shows U affects outcome directly
""")

print("\n" + "="*80)
print("✓ Done! CSV files ready for inspection")
print("="*80 + "\n")
