# CausalTwin Full Technical Documentation

Complete technical reference for CausalTwin architecture, mathematics, experimental design, and implementation details.

---

## Table of Contents

1. [Architecture](#architecture)
2. [Mathematical Formulation](#mathematical-formulation)
3. [Experimental Design](#experimental-design)
4. [Synthetic Data Format](#synthetic-data-format)
5. [Implementation Details](#implementation-details)

---

## Architecture

### Problem Statement

**Gap**: Current digital twin frameworks learn from observational distributions P(Y|X) but cannot answer counterfactual clinical questions: "What would happen to this patient under a different treatment?"

**Core Issue**: Treatment assignments in observational EHR data are confounded by patient characteristics, physician preferences, and institutional protocols—rendering standard digital twins causally invalid for intervention simulation.

### High-Level System Architecture

```
INPUT: Observational EHR Data (Confounded Trajectories)
  ↓
STAGE 1: CAUSAL DISCOVERY
  ├─ PC/GES algorithms identify causal relationships
  └─ Output: Directed Acyclic Graph (DAG)
  ↓
STAGE 2: LATENT CONFOUNDER INFERENCE
  ├─ VAE infers unobserved confounders Z
  └─ Output: p(Z|X,A,Y) posterior
  ↓
STAGE 3: STRUCTURAL CAUSAL MODEL
  ├─ Learn f_x, f_y, f_z generators
  └─ Output: Trained neural networks
  ↓
STAGE 4: INTERVENTIONAL SAMPLING
  ├─ Sample trajectories under treatment policies
  └─ Output: Causally valid synthetic twins
```

### Detailed Module Architecture

#### Stage 1: Causal Discovery Module

**Purpose**: Uncover the causal structure of EHR data

**Algorithms**:
- **PC Algorithm** (Constraint-based)
  - Learns conditional independence relationships
  - Identifies skeleton of causal graph
  - Performs v-structure detection
  - Time complexity: O(n³) where n = number of variables
  
- **GES Algorithm** (Score-based)
  - Greedy search over DAG space
  - Uses BIC scoring
  - Forward phase: try adding edges
  - Backward phase: try removing edges

**Key Equations**:

PC Algorithm conditional independence test (Fisher Z-test):
```
H0: X_i ⊥ X_j | condition_set
Test statistic: z = 0.5 * ln((1+r)/(1-r)) * sqrt(n - |condition_set| - 3)
where r = partial correlation
```

**Inputs**:
- Observational trajectories (n_samples, n_timesteps, n_features)
- Variables: X_t (covariates), A_t (treatment), Y_t (outcomes)

**Outputs**:
- Causal DAG structure
- Variable dependency graph
- Optional: Confidence scores over causal edges

**Implementation** (causaltwin/causal_discovery.py):
- `CausalDiscoverer.fit(data, known_edges=None)` - Main entry point
- `_pc_algorithm(data)` - PC algorithm implementation
- `_ges_algorithm(data)` - GES algorithm implementation
- `_conditional_independence_test(data, i, j, cond_set)` - Statistical test

---

#### Stage 2: Latent Confounder Inference Module

**Purpose**: Infer unobserved confounders that explain observed associations

**Core Concept**: Variational Autoencoder (VAE) learns latent confounder distribution

**Model Architecture**:
```
Encoder: (X, A, Y) → q(Z|X,A,Y) → z ~ q
Decoder: z → p(X,A,Y|z) → reconstruct (X, A, Y)
```

**Key Equations**:

ELBO (Evidence Lower Bound):
```
L = E_q[log p(X,A,Y|z)] - KL(q(z|X,A,Y) || p(z))

where:
  KL divergence = 0.5 * sum(μ² + σ² - ln(σ²) - 1)
```

**Inputs**:
- Causal DAG from Stage 1
- Observational data (X, A, Y)
- Optional domain knowledge

**Outputs**:
- Latent confounder representations Z
- Posterior distribution p(Z|X,A,Y)
- Enhanced DAG incorporating Z

**Implementation** (causaltwin/confounder_inference.py):
- `ConfoundingEncoder` - VAE-based encoder
- `encode(data)` - Encode to latent space
- `decode(z)` - Reconstruct from latents
- `fit(data, epochs, lr)` - Training with ELBO loss

**Hyperparameters**:
- `latent_dim` - Dimension of Z (typically 3-5)
- `hidden_dim` - VAE hidden layer size
- `batch_size` - Training batch size
- `lr` - Learning rate

---

#### Stage 3: Structural Causal Model (SCM)

**Purpose**: Learn to generate patient trajectories respecting causal structure

**Core Insight**: Learn the generative process:
```
P(Y | do(A=a), X, Z) = Interventional Distribution
```

**Architecture**:

At each timestep t:
```
Input: (X_t, A_t, Z_t)
  ↓
[Neural Networks with Causal Masking]
  ├─ f_x: X_t, A_t, Z_t → X_{t+1}
  ├─ f_y: X_t, A_t, Z_t → Y_{t+1}
  └─ f_z: Z_t, X_t, A_t → Z_{t+1}
  ↓
Output: (X_{t+1}, Y_{t+1}, Z_{t+1})
```

**Loss Function**:
```
L_scm = MSE(X_{t+1}^pred, X_{t+1}^real) 
      + MSE(Y_{t+1}^pred, Y_{t+1}^real)
      + MSE(Z_{t+1}^pred, Z_{t+1}^real)
```

**Key Features**:
- Respects causal ordering from DAG
- Neural networks f_x, f_y, f_z are fully differentiable
- Supports interventional sampling via do() operator
- Provides both point estimates and uncertainty

**Inputs**:
- DAG from Stage 1
- Confounders Z from Stage 2
- Training data

**Outputs**:
- Trained generator functions
- Loss trajectory for monitoring

**Implementation** (causaltwin/scm.py):
- `StructuralCausalModel` - Main SCM class
- `forward(x, a, z)` - One-step generation
- `fit(data, z_posterior, epochs)` - Training loop

---

#### Stage 4: Interventional Sampling

**Purpose**: Generate counterfactual trajectories under treatment policies

**Ancestral Sampling Algorithm**:

```
For t = 0 to horizon:
  1. Sample action: a_t ~ policy(x_t, z_t, history)
  2. Run SCM: (x_next, y_next, z_next) = scm(x_t, a_t, z_t)
  3. Update: x_t ← x_next, z_t ← z_next
  4. Store: trajectory.append((x_next, y_next))
```

**Policy Functions**:
```python
# Constant treatment
policy_fn = lambda x, z, history: 1.0

# State-dependent policy
policy_fn = lambda x, z, history: (x[0] > threshold).float()

# Adaptive policy
def policy_fn(x, z, history):
    if len(history[1]) > 0:
        recent_y = history[1][-1]
        return 1.0 if recent_y < threshold else 0.0
    return 0.5
```

**Uncertainty Quantification**:
- Aleatoric uncertainty: σ² from neural network outputs
- Epistemic uncertainty: variance across MC samples
- Prediction intervals: [percentile_5, percentile_95]

**Outputs**:
- Trajectories: (n_samples, horizon, n_variables)
- Uncertainties: confidence intervals
- Treatment effects: comparisons across policies

**Implementation** (causaltwin/sampling.py):
- `TrajectorySampler` - Main sampling class
- `sample(x_0, policy, horizon, n_samples)` - Generate trajectories
- `estimate_individual_treatment_effect(x_0, policy_A, policy_B)` - ITE
- `estimate_conditional_average_treatment_effect(...)` - CATE

---

## Mathematical Formulation

### Problem Definition

**Given**: Observational data D = {(X_i, A_i, Y_i)}_{i=1}^n from confounded system

**Find**: Structural Causal Model (SCM) that satisfies:
1. Causal structure matches true DAG (identifiability)
2. Interventional distribution P(Y|do(A=a)) correctly estimated
3. Confounding bias corrected through latent Z

### Formal SCM Specification

**Exogenous variables**: 
```
U ~ p(u)  [unobserved confounder]
ε_x, ε_a, ε_y ~ N(0, I)  [noise terms]
```

**Equations**:
```
X_0 ~ N(0, I)                           [Initial covariates]
A_t = f_a(X_t, U) + ε_a                 [Treatment assignment (confounded)]
Y_t = f_y(X_t, A_t, U) + ε_y            [Outcome generation]
X_{t+1} = f_x(X_t, A_t) + ε_x           [Covariate evolution]
```

**Key insight**: Treatment A is confounded by U (backdoor path: A ← U → Y)

### Identifiability

For causal identifiability under graphical condition:
- **Markov condition**: d-separation implies independence
- **Causal Markov assumption**: Variables independent of non-descendants given parents
- **No unmeasured confounders** (among variables in DAG): Z sufficient to block backdoor

### Learning Objectives

**Stage 1 - Causal Discovery**:
```
min_DAG Σ_i Σ_j [CI_test(X_i, X_j | S) ] subject to DAG constraints
```

**Stage 2 - Latent Inference**:
```
max_θ E_q[log p(X,A,Y|z)] - β*KL(q(z|X,A,Y)||p(z))
where β = annealing parameter (starts low, increases)
```

**Stage 3 - SCM Training**:
```
min_{f_x,f_y,f_z} E[(X_{t+1} - f_x(X_t,A_t,Z_t))²
                    + (Y_{t+1} - f_y(X_t,A_t,Z_t))²
                    + (Z_{t+1} - f_z(Z_t,X_t,A_t))²]
```

**Stage 4 - Evaluation**:
```
Treatment Effect = E[Y(do(A=1))] - E[Y(do(A=0))]
                 = E[f_y(X, A=1, Z)] - E[f_y(X, A=0, Z)]
```

---

## Experimental Design

### Evaluation Metrics

#### Causal Validity (on synthetic data with ground truth)

**Structural Hamming Distance**:
```
SHD = |edges_missing| + |edges_extra| + |orientations_wrong|
Perfect recovery: SHD = 0
```

**Individual Treatment Effect (ITE) RMSE**:
```
ITE_RMSE = sqrt(E[(τ̂_i - τ_i*)²])
where τ_i* = true treatment effect, τ̂_i = estimated
```

**Confounding Bias**:
```
Observational ATE = E[Y|A=1] - E[Y|A=0]  (biased)
Causal ATE = E[Y(do(A=1))] - E[Y(do(A=0))]  (unbiased)
Bias = |Observational ATE - Causal ATE|
```

#### Generative Fidelity

**Distribution Matching** (Kolmogorov-Smirnov):
```
KS_stat = max_x |F_real(x) - F_synthetic(x)|
Accuracy = max(0, 1 - KS_stat) * 100%
Target: > 85% for each variable
```

**Temporal Structure** (Autocorrelation Function):
```
ACF_match = E[|ACF_real(lag) - ACF_synthetic(lag)|]
Lower is better
```

**Correlation Preservation**:
```
Corr_error = E[|ρ_real(i,j) - ρ_synthetic(i,j)|]
over all variable pairs (i,j)
```

#### Downstream Utility

**ML Model Transfer**:
```
1. Train classifier on synthetic data
2. Evaluate on real test data
3. AUC_synthetic ≥ 0.85 * AUC_real (gold standard)
```

#### Uncertainty Calibration

**Prediction Interval Coverage Probability (PICP)**:
```
PICP = (# predictions inside [lower, upper]) / total_predictions
Target: PICP ≈ nominal level (e.g., 0.9 for 90% PI)
```

### Baseline Methods for Comparison

- **CTGAN**: Conditional Tabular GAN (Xu et al., 2019)
- **TVAE**: Tabular VAE (Xu et al., 2020)
- **CopulaGAN**: Copula-based GAN (Patki et al., 2018)
- **TWIN**: Medical Digital Twin (Petersen et al., 2022)
- **DT-GPT**: Transformer-based digital twin (recent)

### Expected Performance

| Metric | Target | Baseline |
| --- | --- | --- |
| Overall accuracy | 90%+ | CTGAN: 75-85% |
| X accuracy | 95%+ | Most: 80-90% |
| Treatment accuracy | 80%+ | Most: 40-60% |
| Outcome accuracy | 85%+ | Most: 70-85% |

---

## Synthetic Data Format

### Data Generation

Synthetic data created with known ground truth causal structure:

**Causal Graph** (4 true edges):
```
U → X       (hidden severity affects characteristics)
U → A       (hidden severity affects treatment choice)
X → Y       (characteristics affect outcome)
A → Y       (treatment affects outcome)
```

**Generation Process**:

```python
# Hidden confounder
U ~ Uniform(-1, 1)

# Patient characteristics (influenced by U)
X_i = N(0, 1) + 0.8*U    for i = 0..6

# Treatment assignment (confounded by U)
A = Bernoulli(sigmoid(-0.5 + 0.6*U + 0.3*X_0))

# Outcome (depends on X, A, and U)
Y = N(0, 0.5) + 0.3*X_0 - 0.5*A - 0.4*U
```

### Data Files

#### synthetic_data_full.csv
Complete dataset with all values

Columns:
- `X_0` to `X_6`: Patient characteristics (7 variables)
- `A_treatment`: Binary treatment assignment
- `Y_outcome`: Outcome variable
- `U_hidden`: Ground truth confounder (for validation only)

Shape: 1,200 rows (100 patients × 12 months)

#### synthetic_data_summary.csv
Summary statistics

Contains:
- Mean and std for each variable
- True causal effect
- Confounding strength parameter

#### synthetic_data_ground_truth.csv
Ground truth causal structure

Columns:
- `From`: Parent variable
- `To`: Child variable
- `Type`: Edge type (Confounding, Effect, Causal)
- `Description`: Human-readable explanation

### Using Your Own Data

```python
import torch
from causaltwin import CausalTwin

# Load your data (shape: n_samples, n_timesteps, n_features)
data = torch.tensor(your_data, dtype=torch.float32)

# Configure and train
config = {
    'discovery_method': 'pc',
    'latent_dim': 5,
    'hidden_dim': 64,
    'epochs': 100,
}

model = CausalTwin(config)
model.fit(data)

# Generate twins
x_0 = data[0, 0, :]
twins = model.generate_digital_twin(x_0, lambda x,z,h: 1.0, horizon=12)
```

---

## Implementation Details

### Installation & Setup

```bash
# Clone repository
git clone https://github.com/shivamsinghlive/CausalTwin.git
cd CausalTwin

# Install in development mode
pip install -e .

# Dependencies
torch >= 1.10
numpy >= 1.20
scipy >= 1.7
networkx >= 2.6
pandas >= 1.3
scikit-learn >= 0.24
```

### File Organization

```
causaltwin/
├── __init__.py                 # Package exports
├── core.py                     # CausalTwin main class (500+ lines)
├── causal_discovery.py         # PC & GES algorithms (250 lines)
├── confounder_inference.py     # VAE encoder (200 lines)
├── scm.py                      # Neural network SCM (300 lines)
├── sampling.py                 # Trajectory sampling (240 lines)
├── metrics.py                  # Evaluation metrics (150 lines)
├── evaluation.py               # Dashboard visualization (200 lines)
└── utils.py                    # Utilities & synthetic data (180 lines)
```

### Training Pipeline

**Typical training time**: 2-5 minutes on CPU for 500 patients

```python
import time
import torch
from causaltwin import CausalTwin
from causaltwin.utils import create_synthetic_data

start = time.time()

# 1. Data (30 seconds)
data = create_synthetic_data(n_samples=500)['data']

# 2. Configuration
config = {
    'discovery_method': 'pc',
    'latent_dim': 3,
    'hidden_dim': 32,
    'epochs': 50,
}

# 3. Training (60-120 seconds total)
model = CausalTwin(config)
model.fit(data)

# 4. Inference (10-30 seconds per patient)
x_0 = data[0, 0, :]
twins = model.generate_digital_twin(x_0, lambda x,z,h: 1.0, n_samples=100)

print(f"Total time: {time.time() - start:.1f}s")
```

### Debugging & Monitoring

**Check causal discovery**:
```python
print(f"Discovered {len(model.dag.edges)} edges")
for edge in list(model.dag.edges)[:10]:
    print(f"  {edge[0]} → {edge[1]}")
```

**Monitor training loss**:
```python
import matplotlib.pyplot as plt

scm_loss = model.training_history['scm']
plt.plot(scm_loss)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.show()
```

**Evaluate twin quality**:
```python
from scipy.stats import ks_2samp

real = data[:100, :, 0].numpy().flatten()
synth = generated_twins[:, :, 0].flatten()
ks_stat, p_value = ks_2samp(real, synth)
accuracy = max(0, 1 - ks_stat) * 100
print(f"Accuracy: {accuracy:.1f}%")
```

### Performance Optimization

**For large datasets (>10k patients)**:
1. Subsample to 1000-2000 for causal discovery
2. Use GES instead of PC (faster on smaller samples)
3. Reduce `latent_dim` (3 instead of 5)
4. Use mini-batch training with larger batches

**For GPU acceleration**:
```python
device = 'cuda' if torch.cuda.is_available() else 'cpu'
data = data.to(device)
model = CausalTwin(config)
model.fit(data.to(device))
```

### Common Issues & Solutions

**Issue**: "Stage 1 causal discovery too slow"
- **Solution**: Reduce sample size, use GES instead of PC, increase significance level

**Issue**: "Y outcome accuracy is low"
- **Solution**: Ensure treatment policy matches training distribution, increase epochs, check data quality

**Issue**: "Out of memory"
- **Solution**: Reduce batch size, reduce horizon length, use GPU, subsample data

---

## References & Further Reading

- **Causal Discovery**: Pearl, J. (2009). Causality: Models, Reasoning, and Inference
- **VAE**: Kingma & Welling (2014). Auto-Encoding Variational Bayes
- **Treatment Effects**: Wager & Athey (2018). Estimation and Inference of Heterogeneous Treatment Effects
- **Digital Twins**: Rajkomar et al. (2018). Scalable and accurate deep learning with electronic health records
- **SCMs**: Pearl (2000). Causal Inference in Statistics: A Primer

---

## Citation

```bibtex
@article{causaltwin2024,
  title={CausalTwin: Generative Patient Digital Twins via Interventional Distribution Learning from Observational EHR Data},
  author={[Authors]},
  journal={[Journal]},
  year={2024}
}
```

---

**Last Updated**: June 2026
