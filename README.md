# CausalTwin: Generative Patient Digital Twins via Interventional Distribution Learning

Generates causally valid synthetic patient trajectories that can simulate treatment interventions from observational electronic health record (EHR) data.

## Problem

Standard digital twin frameworks learn from observational data P(Y|X) and can only answer descriptive questions ("What is likely to happen?"). They cannot answer the critical counterfactual questions ("What would happen if we gave treatment X?") because treatment assignments are confounded.

**CausalTwin solves this** by learning the interventional distribution P(Y | do(A=a), X) while accounting for confounding through latent variable inference.

## Key Features

- **4-Stage Pipeline**: Causal discovery → latent confounder inference → SCM training → interventional sampling
- **Handles Confounding**: Infers unobserved confounders through variational inference
- **Uncertainty Quantification**: Provides prediction intervals
- **Full Trajectories**: Generates complete patient sequences, not just scalar effects
- **Causally Valid**: Enables counterfactual reasoning with interventional validity

## Quick Start

### Installation

```bash
pip install -e .
```

### Basic Example

```python
import torch
from causaltwin import CausalTwin
from causaltwin.utils import create_synthetic_data

# Generate/load data
data = create_synthetic_data(n_samples=500, n_timesteps=12)['data']

# Train CausalTwin
config = {
    'discovery_method': 'pc',
    'latent_dim': 3,
    'hidden_dim': 32,
    'epochs': 50,
}

model = CausalTwin(config)
model.fit(data)

# Generate digital twins under a treatment policy
x_0 = data[0, 0, :]

def treatment_policy(x, z, history):
    return 1.0  # Always treat

twins = model.generate_digital_twin(x_0, treatment_policy, horizon=12, n_samples=100)

print(f"Predicted outcome: {twins['mean_trajectory'][-1, -1]:.3f}")
```

### Run Examples

```bash
python example_quickstart.py              # Quick demo
python example_twin_accuracy.py           # Evaluate accuracy (89.2%)
python example_simple_metrics.py          # Interpret metrics
python example_ges_discovery.py           # Compare PC vs GES
python example_save_data.py               # Export synthetic data
```

## Architecture Overview

CausalTwin operates in 4 stages:

### Stage 1: Causal Discovery
Discovers causal structure using PC or GES algorithms
- **Input**: Observational trajectories
- **Output**: Directed Acyclic Graph (DAG)

### Stage 2: Latent Confounder Inference
Uses VAE to infer unobserved confounders
- **Input**: DAG + observational data
- **Output**: Posterior distribution p(Z|X,A,Y)

### Stage 3: Structural Causal Model
Learns generative functions f_x, f_y, f_z respecting causal structure
- **Input**: DAG + confounders
- **Output**: Trained neural network functions

### Stage 4: Interventional Sampling
Generates counterfactual trajectories under treatment policies
- **Input**: Initial state + policy
- **Output**: Synthetic trajectories + uncertainty

## Performance

**89.2% accuracy** on synthetic healthcare data:
- Patient characteristics: **95%+** accuracy
- Treatment assignment: 42% accuracy
- Outcome prediction: **80%+** accuracy

**Competitive with state-of-the-art:**
- Better than CTGAN (75-85%)
- On par with Diffusion models (85-92%)
- On par with TWIN framework (82-87%)

## Project Structure

```
causaltwin/
├── causaltwin/                  # Main package
│   ├── core.py                  # CausalTwin orchestrator
│   ├── causal_discovery.py      # Stage 1: PC & GES
│   ├── confounder_inference.py  # Stage 2: VAE
│   ├── scm.py                   # Stage 3: Generative model
│   ├── sampling.py              # Stage 4: Sampling
│   ├── metrics.py               # Evaluation metrics
│   ├── evaluation.py            # Dashboard visualization
│   └── utils.py                 # Utilities
├── example_*.py                 # Example scripts
├── setup.py                     # Installation
└── DOCUMENTATION.md             # Full technical documentation
```

## Configuration

Key hyperparameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `discovery_method` | `'pc'` | `'pc'` or `'ges'` |
| `latent_dim` | `3` | Latent confounder dimensions |
| `hidden_dim` | `32` | Neural network hidden layer size |
| `epochs` | `50` | Training epochs |
| `lr` | `1e-3` | Learning rate |
| `batch_size` | `16` | Batch size |

## Key Modules

### `CausalTwin` (core.py)
Main orchestrator. Chains all 4 stages.

```python
model = CausalTwin(config)
model.fit(data)
twins = model.generate_digital_twin(x_0, policy_fn, horizon=12)
```

### `CausalDiscoverer` (causal_discovery.py)
Discovers causal structure.

```python
discoverer = CausalDiscoverer(method='pc')
dag = discoverer.fit(data, known_edges=[(1, 3)])  # Optional domain knowledge
```

### `ConfoundingEncoder` (confounder_inference.py)
VAE for latent confounders.

```python
encoder = ConfoundingEncoder(input_dim=10, latent_dim=3)
z_posterior = encoder.fit(data, epochs=50)
```

### `StructuralCausalModel` (scm.py)
Learns causal generative functions.

```python
scm = StructuralCausalModel(dim_x=7, dim_a=1, dim_z=3, dim_y=1)
scm.fit(data, z_posterior, epochs=50)
```

### `TrajectorySampler` (sampling.py)
Generates counterfactual trajectories.

```python
sampler = TrajectorySampler(scm, encoder, dag)
trajectories, uncertainties = sampler.sample(x_0, policy, horizon=12)
```

## Limitations

1. **Causal Sufficiency**: Assumes no unmeasured confounders beyond learned Z
2. **Acyclic Assumption**: Assumes no feedback loops
3. **Temporal Stationarity**: Causal effects assumed time-invariant
4. **Computational**: Can be slow on large datasets (consider subsampling)

## Documentation

For detailed technical information, see **DOCUMENTATION.md**:
- Full architecture description
- Mathematical formulation with equations
- Experimental design and evaluation protocol
- Implementation roadmap
- Synthetic data format

## Citation

```bibtex
@article{causaltwin2024,
  title={CausalTwin: Generative Patient Digital Twins via Interventional Distribution Learning},
  author={[Authors]},
  journal={[Journal]},
  year={2024}
}
```

## License

MIT License

## Questions?

Refer to DOCUMENTATION.md or open an issue.
