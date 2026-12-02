# CausalTwin Architecture

Complete system architecture, module structure, and data flow.

## v0.2 Correction Changelog (read first)

v0.1 documented a 4-stage pipeline that the code did not actually implement. v0.2
corrects the following, each with a regression test in `tests/`:

| Defect (v0.1) | Fix (v0.2) |
|---|---|
| Latent Z built from a `shuffle=True` loader, then consumed in sequential order → Z misaligned with (patient, t). | Default path drops the latent and uses **g-computation**; the SCM pairs `(t-1, t)` transitions directly (`test_transition_pairs_aligned_not_shuffled`). |
| Discovered DAG stored but never used; `causal_consistency_loss` returned 0. | **Modular SCM**: one structural equation per node, masked to its parents; non-parents get zero gradient (`test_scm_respects_dag_non_parents_zero_gradient`). |
| `do()` only changed the policy's return value; backdoor edges never severed. | **Graph surgery**: override node + sever incoming edges + propagate (`test_do_intervention_severs_and_propagates`). |
| "Unobserved" confounder U packed into observed features. | Generator tags U as role `u` and withholds it; `hidden_confounding` toggles observed/hidden. |
| Constant treatment effect → PEHE/CATE degenerate. | **Heterogeneous** covariate-dependent effects + exact oracle counterfactuals. |
| Discovery flattened time; wrong Fisher-Z tail; fake "BIC". | **Dynamic** intra/inter DAG; correct Fisher-Z; correct Gaussian BIC. |
| VAE deconfounder reconstructed Y (outcome leakage). | **Time-Series Deconfounder** over treatment history only; multi-cause caveat documented. |
| Heuristic metric strings; "89.2% accuracy". | **Unified evaluation suite** with standard, citable metrics. |

**Benchmarks & experiments (implemented).** Two simulators with oracle
counterfactuals live under `causaltwin/benchmarks/`: the custom longitudinal SCM
(`synthetic.py`) and the standard PK-PD tumour-growth model (`cancer_simulation.py`,
Geng et al. 2017 / CRN / Causal Transformer). Both expose exact potential outcomes
via a known stochastic recursion, since causal-accuracy metrics need both Y(A=1) and
Y(A=0) per patient — a property no real observational dataset has. Reproducible
studies live under `experiments/` (`run_synthetic.py`, `run_cancer_sim.py`), the
latter comparing g-computation against naive and linear S-learner baselines. Oracle
and recovery contracts are pinned in `tests/test_cancer_sim.py`.

**Planned / not yet implemented**: further external benchmarks (IHDP, ACIC) and
neural baseline wrappers (CRN, G-Net, Causal Transformer, CEVAE). The legacy
"System Overview" below describes the original conceptual design; the corrected
behaviour is the table above plus `README.md`.

## System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                  CAUSALTWIN FRAMEWORK                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  INPUT: Observational EHR Data (Confounded Trajectories)       │
│  Shape: (n_patients, n_timesteps, n_variables)                 │
│                                                                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ STAGE 1: CAUSAL DISCOVERY (causaltwin/causal_discovery) │   │
│  ├─────────────────────────────────────────────────────────┤   │
│  │ Input:  Observational data (n_samples, n_features)      │   │
│  │ Method: PC or GES algorithm                             │   │
│  │ Output: Directed Acyclic Graph (DAG)                    │   │
│  │ Time:   30-60 seconds                                   │   │
│  └─────────────────────────────────────────────────────────┘   │
│                           ↓                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ STAGE 2: LATENT CONFOUNDER INFERENCE                    │   │
│  │ (causaltwin/confounder_inference)                       │   │
│  ├─────────────────────────────────────────────────────────┤   │
│  │ Input:  DAG + observational data                        │   │
│  │ Method: Variational Autoencoder (VAE)                   │   │
│  │ Output: p(Z|X,A,Y) posterior distribution               │   │
│  │ Time:   30-60 seconds (50 epochs)                       │   │
│  └─────────────────────────────────────────────────────────┘   │
│                           ↓                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ STAGE 3: STRUCTURAL CAUSAL MODEL TRAINING               │   │
│  │ (causaltwin/scm)                                        │   │
│  ├─────────────────────────────────────────────────────────┤   │
│  │ Input:  DAG + confounders + observational data          │   │
│  │ Method: Neural networks respecting causal ordering      │   │
│  │ Output: Trained generators f_x, f_y, f_z               │   │
│  │ Time:   30-90 seconds (50 epochs)                       │   │
│  └─────────────────────────────────────────────────────────┘   │
│                           ↓                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ STAGE 4: INTERVENTIONAL TRAJECTORY SAMPLING             │   │
│  │ (causaltwin/sampling)                                   │   │
│  ├─────────────────────────────────────────────────────────┤   │
│  │ Input:  Initial state x_0, treatment policy             │   │
│  │ Method: Ancestral sampling under interventions          │   │
│  │ Output: Synthetic trajectories + uncertainty            │   │
│  │ Time:   10-30 seconds per patient                       │   │
│  └─────────────────────────────────────────────────────────┘   │
│                           ↓                                      │
│  OUTPUT: Causally Valid Digital Twins                           │
│  Shape: (n_samples, horizon, n_variables)                       │
│  + Uncertainty estimates, treatment effects                     │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Module Dependency Graph

```
┌─────────────────────────────────────────────────────────────┐
│                      core.py (Orchestrator)                 │
│                  - CausalTwin (main class)                  │
│                  - Chains all 4 stages                      │
└──────────────────────────┬──────────────────────────────────┘
                           │
        ┌──────────────────┼──────────────────┬────────────────┐
        │                  │                  │                │
        ↓                  ↓                  ↓                ↓
┌──────────────┐  ┌───────────────┐  ┌──────────┐  ┌────────────┐
│   Stage 1    │  │    Stage 2    │  │ Stage 3  │  │  Stage 4   │
├──────────────┤  ├───────────────┤  ├──────────┤  ├────────────┤
│ causal_      │  │ confounder_   │  │   scm    │  │  sampling  │
│ discovery    │  │ inference     │  │          │  │            │
│              │  │               │  │          │  │            │
│ PC algorithm │  │ VAE encoder   │  │ Neural   │  │ Ancestral  │
│ GES          │  │ Posterior Z   │  │ networks │  │ sampling   │
│              │  │               │  │ f_x,f_y  │  │ ITE/CATE   │
│ → DAG        │  │ → Z dist      │  │ f_z      │  │            │
│              │  │               │  │          │  │ → Twin     │
│              │  │               │  │ → f_z    │  │    traj    │
└──────────────┘  └───────────────┘  └──────────┘  └────────────┘
        ↓                  ↓                  ↓                ↓
        └──────────────────┼──────────────────┴────────────────┘
                           │
                           ↓
                    ┌──────────────────┐
                    │  utils.py        │
                    │  metrics.py      │
                    │  evaluation.py   │
                    │                  │
                    │ Helpers & viz    │
                    └──────────────────┘
```

## Data Flow Diagram

```
Real EHR Data
├─ Patient characteristics (X): [X_0, X_1, ..., X_6]
├─ Treatment assignment (A): [A_t for each timestep]
├─ Outcomes (Y): [Y_t for each timestep]
└─ Hidden confounders (U): [unobserved]

         ↓ (input to all stages)

STAGE 1: Causal Discovery
  Input:  Flattened data (n_samples*n_timesteps, n_features)
  Process: PC/GES algorithm learns independence relationships
  Output: DAG edges {(i,j): X_i → X_j}
  
         ↓ (DAG + original data)

STAGE 2: Latent Inference
  Input:  DAG, concatenated (X, A, Y)
  Process: VAE encodes (X,A,Y) → latent Z
  Output: Posterior p(Z|X,A,Y), latent samples
  
         ↓ (DAG + Z samples + original data)

STAGE 3: SCM Training
  Input:  Sequential pairs: (X_t, A_t, Y_t, Z_t) → (X_{t+1}, Y_{t+1}, Z_{t+1})
  Process: Train f_x, f_y, f_z neural networks
  Output: Learned generators with gradients
  
         ↓ (trained f_x, f_y, f_z)

STAGE 4: Sampling
  Input:  x_0 (initial state), policy(x,z,history), horizon
  Loop for t = 0 to horizon:
    ├─ a_t = policy(x_t, z_t, history)
    ├─ x_{t+1}, y_{t+1}, z_{t+1} = scm(x_t, a_t, z_t)
    └─ store (x_{t+1}, y_{t+1})
  Output: Trajectory (horizon, n_vars), uncertainties
```

## Component Details

### Stage 1: CausalDiscoverer

**File**: `causaltwin/causal_discovery.py`

**Class**: `CausalDiscoverer`

**Methods**:
```
fit(data, known_edges=None) → DAG
  └─ If method='pc': _pc_algorithm(data)
  └─ If method='ges': _ges_algorithm(data)

_pc_algorithm(data) → DAG
  └─ Phase 1: Learn skeleton (remove edges by conditional independence)
  └─ Phase 2: Orient edges (v-structure detection)

_ges_algorithm(data) → DAG
  └─ Forward: Greedily add edges
  └─ Backward: Greedily remove edges
  └─ Score with BIC

_conditional_independence_test(data, i, j, cond_set) → bool
  └─ Partial correlation + Fisher Z-test
```

**Input/Output**:
```
Input:  (n_samples, n_features) observational data
Output: nx.DiGraph with edges representing causal relationships
```

---

### Stage 2: ConfoundingEncoder

**File**: `causaltwin/confounder_inference.py`

**Class**: `ConfoundingEncoder` (extends nn.Module)

**Architecture**:
```
Encoder Network:
  Input (X,A,Y): concatenated features
  ↓ [Linear(input_dim, 128)]
  ↓ [ReLU]
  ↓ [Linear(128, 64)]
  ↓ [ReLU]
  ├─ μ: [Linear(64, latent_dim)]
  └─ log_σ: [Linear(64, latent_dim)]

Reparameterization:
  z = μ + σ * ε  where ε ~ N(0,I)

Decoder Network:
  Input: z
  ↓ [Linear(latent_dim, 64)]
  ↓ [ReLU]
  ↓ [Linear(64, 128)]
  ↓ [ReLU]
  ↓ [Linear(128, input_dim)]
  Output: reconstructed (X,A,Y)
```

**Loss Function**:
```
ELBO = E_q[log p(X,A,Y|z)] - β*KL(q(z|X,A,Y)||p(z))
     = Reconstruction Loss + KL Divergence
```

**Methods**:
```
fit(data, epochs, batch_size, lr) → loss_history
encode(data) → Distribution (μ, σ)
decode(z) → Reconstructed (X,A,Y)
```

---

### Stage 3: StructuralCausalModel

**File**: `causaltwin/scm.py`

**Class**: `StructuralCausalModel` (extends nn.Module)

**Architecture**:
```
Three Generator Networks:

f_x (Covariate Generator):
  Input: (X_t, A_t, Z_t)
  ├─ Concat → [Linear(dim_x+1+dim_z, 64)]
  ├─ [ReLU] → [Linear(64, 64)]
  ├─ [ReLU] → [Linear(64, dim_x)]
  └─ Output: X_{t+1}

f_y (Outcome Generator):
  Input: (X_t, A_t, Z_t)
  ├─ Concat → [Linear(dim_x+1+dim_z, 64)]
  ├─ [ReLU] → [Linear(64, 64)]
  ├─ [ReLU] → [Linear(64, 2)]  # mean + log_sigma
  └─ Output: y_{t+1} ~ N(μ, σ²)

f_z (Latent Generator):
  Input: (Z_t, X_t, A_t)
  ├─ Concat → [Linear(dim_z+dim_x+1, 64)]
  ├─ [ReLU] → [Linear(64, 64)]
  ├─ [ReLU] → [Linear(64, dim_z)]
  └─ Output: Z_{t+1}
```

**Forward Pass**:
```
forward(x_t, a_t, z_t):
  x_next = f_x(x_t, a_t, z_t)
  y_next = f_y(x_t, a_t, z_t)  # with uncertainty
  z_next = f_z(z_t, x_t, a_t)
  
  return (x_next, y_next, z_next, μ_y, σ_y)
```

**Loss Function**:
```
L = MSE(X_{t+1}^pred, X_{t+1}^real)
  + MSE(Y_{t+1}^pred, Y_{t+1}^real)
  + MSE(Z_{t+1}^pred, Z_{t+1}^real)
```

---

### Stage 4: TrajectorySampler

**File**: `causaltwin/sampling.py`

**Class**: `TrajectorySampler`

**Methods**:
```
sample(x_0, policy, horizon, n_samples) → (trajectories, uncertainties)
  │
  ├─ For each sample in parallel:
  │  └─ Initialize: x_t = x_0, z_t ~ q(z|x_0), history = []
  │  │
  │  └─ For t = 0 to horizon:
  │     ├─ a_t = policy(x_t, z_t, history)
  │     ├─ (x_next, y_next, z_next, μ, σ) = scm(x_t, a_t, z_t)
  │     ├─ Append to trajectory
  │     ├─ Update uncertainties (aleatoric + epistemic)
  │     └─ x_t ← x_next, z_t ← z_next
  │
  └─ Stack & return: (trajectories, uncertainties)

estimate_individual_treatment_effect(x_0, policy_A, policy_B) → (ITE, std)
  └─ sample under policy_A, sample under policy_B
  └─ ITE = E[Y(A=1)] - E[Y(A=0)]

estimate_conditional_average_treatment_effect(...) → (CATE, std)
  └─ Batch ITE over multiple x_0 values
```

---

## Key Data Structures

### DAG (Directed Acyclic Graph)

```python
import networkx as nx

dag = nx.DiGraph()
dag.add_nodes_from(range(10))  # 10 variables
dag.add_edge(0, 5)              # X_0 → Y
dag.add_edge(7, 8)              # A → Y

# Access:
list(dag.predecessors(8))       # [7] - parents of Y
list(dag.successors(0))         # [5, 8] - children of X_0
nx.is_directed_acyclic_graph(dag)  # True
```

### Posterior Distribution

```python
# From VAE encoder
dist = encoder.encode(data)

# dist is a torch.distributions.Normal
z_samples = dist.sample(n_samples=100)  # (100, latent_dim)
log_prob = dist.log_prob(z)             # log p(z|X,A,Y)
```

### Trajectories

```python
trajectories = torch.tensor([
    [[X_0_t0, X_1_t0, ..., A_t0, Y_t0],   # Patient 0, time 0
     [X_0_t1, X_1_t1, ..., A_t1, Y_t1],   # Patient 0, time 1
     ...
     [X_0_tH, X_1_tH, ..., A_tH, Y_tH]],  # Patient 0, time H
    
    [[X_0_t0, ...], ...],                 # Patient 1
    ...
])
# Shape: (n_samples, horizon, n_variables)
```

---

## Configuration Parameters

```python
config = {
    # Stage 1: Causal Discovery
    'discovery_method': 'pc',          # 'pc' or 'ges'
    'significance_level': 0.05,        # α for independence tests
    
    # Stage 2: Confounder Inference
    'latent_dim': 3,                   # Dimension of Z
    
    # Stage 3 & 4: SCM & Training
    'hidden_dim': 32,                  # Neural network width
    'lr': 1e-3,                        # Learning rate
    'epochs': 50,                      # Training epochs
    'batch_size': 16,                  # Batch size
}

model = CausalTwin(config)
```

---

## Code Example: Full Pipeline

```python
import torch
from causaltwin import CausalTwin
from causaltwin.utils import create_synthetic_data

# 1. Data
data = create_synthetic_data(n_samples=500)['data']  # (500, 12, 10)

# 2. Configure
config = {
    'discovery_method': 'pc',
    'latent_dim': 3,
    'hidden_dim': 32,
    'epochs': 50,
}

# 3. Train end-to-end
model = CausalTwin(config)
model.fit(data)

# Access trained components:
print(model.dag.edges)  # Learned causal structure
print(model.z_posterior)  # Learned confounder distribution
print(model.scm)  # Trained SCM

# 4. Generate twins
x_0 = data[0, 0, :]  # Initial patient state

def policy(x, z, history):
    return 1.0  # Always treat

twins = model.generate_digital_twin(
    x_0,
    policy_fn=policy,
    horizon=12,
    n_samples=100
)

# Outputs:
print(twins['mean_trajectory'].shape)   # (12, 8)
print(twins['trajectories'].shape)      # (100, 12, 8)
print(twins['uncertainty'].shape)       # (12, 8)
print(twins['percentile_5'].shape)      # (12, 8)
print(twins['percentile_95'].shape)     # (12, 8)

# 5. Evaluate
ate = model.counterfactual_comparison(
    x_0,
    policy_A=lambda x,z,h: 1.0,  # Treat
    policy_B=lambda x,z,h: 0.0,  # Control
)

print(ate['treatment_effect'])  # Effect of treatment
```

---

## Performance Characteristics

### Time Complexity

| Stage | Operation | Time Complexity |
|-------|-----------|-----------------|
| 1 | PC algorithm | O(n³) where n = # variables |
| 1 | GES algorithm | O(n² * T) where T = # iterations |
| 2 | VAE training | O(n_samples * epochs) |
| 3 | SCM training | O(n_samples * epochs) |
| 4 | Per patient | O(horizon * n_samples) |

### Space Complexity

| Component | Space |
|-----------|-------|
| DAG | O(n²) edges |
| VAE | O(input_dim * hidden_dim) parameters |
| SCM | O(3 * hidden_dim²) parameters (3 networks) |
| Trajectories | O(n_samples * horizon * n_vars) |

### Typical Runtime (500 patients, 12 timesteps, 10 variables)

```
Stage 1: 30-60 seconds   (PC algorithm)
Stage 2: 30-60 seconds   (VAE, 50 epochs)
Stage 3: 30-90 seconds   (SCM, 50 epochs)
Stage 4: 10-30 sec/patient (ancestral sampling)

Total training: 2-5 minutes
Per-patient generation: 10-30 seconds
```

---

## Extension Points

### Custom Causal Discovery

```python
class MyDiscoverer(CausalDiscoverer):
    def _my_algorithm(self, data):
        # Your custom algorithm
        pass
```

### Custom Policy Functions

```python
def adaptive_policy(x, z, history):
    """Adaptive treatment based on patient trajectory"""
    if len(history[1]) > 0:
        recent_outcome = history[1][-1]
        return 1.0 if recent_outcome < threshold else 0.0
    return 0.5

twins = model.generate_digital_twin(x_0, adaptive_policy)
```

### Domain Knowledge Integration

```python
# Tell causal discovery about known relationships
known_edges = [
    (7, 8),  # A → Y (treatment causes outcome)
    (9, 7),  # U → A (confounder affects treatment)
]

model.fit(data, known_edges=known_edges)
```

---

**Last Updated**: June 2026
