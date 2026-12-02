# CausalTwin

**Generative patient digital twins via DAG-structured causal intervention.**

CausalTwin learns the *interventional* distribution P(Y | do(A), X) from longitudinal
(EHR-style) observational data and generates counterfactual patient trajectories
under chosen treatment regimes. It pairs a corrected DAG-aware generative model with
a **unified evaluation suite** that scores synthetic data on both generative-quality
and causal-validity axes.

> Version 0.2 is a ground-up correction of the original prototype. The earlier code
> stored the discovered DAG but never used it, fed a shuffle-misaligned latent into
> the SCM, kept the "unobserved" confounder inside the observed features, and reported
> heuristic accuracy numbers. Those are fixed; see `ARCHITECTURE.md` for the changelog.

## Method (what the code actually does)

1. **Dynamic causal discovery** (`causal_discovery.py`) — learns a temporal DAG as
   two adjacency matrices (`intra` within a time slice, `inter` for lag-1), using a
   correct Gaussian-BIC search with a temporal prior and role tiers
   (covariates → treatment → outcome). A correct Fisher-Z partial-correlation test is
   also provided.
2. **DAG-structured neural SCM** (`scm.py`) — one neural structural equation per node
   that takes *only its parents* as input (masked by the discovered DAG). The
   factorization is `∏_v p(v | pa(v))`; `do(A=a)` is exact graph surgery (override the
   node, sever its incoming edges, propagate). Non-parents provably receive zero
   gradient.
3. **g-computation sampling** (`sampling.py`) — Monte-Carlo g-formula rollout under a
   treatment regime; one-step CATE from the outcome equation; decomposed **aleatoric**
   (per-node σ) and **epistemic** (deep-ensemble) uncertainty.
4. **(optional) Time-Series Deconfounder** (`confounder_inference.py`) — a recurrent
   factor model over the *treatment* history (never the outcome) that yields a
   substitute confounder for the multi-cause hidden-confounding case (Bica et al. 2020).

**Identifiability.** The default (g-computation) is valid under *consistency,
sequential ignorability, and positivity*. Under genuine hidden confounding it is
biased — by design we demonstrate this and offer the deconfounder + sensitivity
analysis rather than hiding it.

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e .
```

```python
import torch
from causaltwin import CausalTwin
from causaltwin.benchmarks import make_synthetic, make_cancer_sim

# Benchmark with heterogeneous effects + oracle counterfactuals
d = make_synthetic(n_samples=600, n_timesteps=12, hidden_confounding=False)
# ...or the standard PK-PD tumour-growth benchmark (CRN / Causal Transformer):
# d = make_cancer_sim(n_samples=600, n_timesteps=12, hidden_confounding=False)

model = CausalTwin({"n_ensemble": 2, "epochs": 100, "hidden_dim": 64})
model.fit(d["data"], schema=d["schema"])

# Treatment-effect estimates (per patient/timestep) and a counterfactual twin
ate = model.estimate_ate(d["data"])
init = d["data"][0, 0, d["schema"].observed_idx]
twin = model.generate_twin(init, horizon=12, regime=1.0, n_mc=100)
```

## Evaluation suite

```python
from causaltwin import evaluation as ev

cate = model.estimate_cate(d["data"])
print(ev.format_report("Causal validity", ev.evaluate_causal(cate, d["true_ite"])))
# evaluate_generative(...) covers MMD/Wasserstein, TSTR/TRTS utility, DCR/NNDR/MIA
# privacy, precision/coverage diversity, ECE/Brier calibration, fairness, SHAP-like
# feature-importance similarity.
```

| Axis | Metrics |
|---|---|
| **Causal (primary)** | √PEHE, ε_ATE, ε_ATT, counterfactual nRMSE/horizon, DTW, trajectory MSE, NLL, CRPS, PICP, coverage |
| **Generative (shared)** | MMD, Wasserstein, JS; TSTR/TRTS; DCR, NNDR, membership-inference AUC; precision/coverage/entropy; ECE, Brier; demographic parity, equal opportunity; feature-importance similarity |

## Benchmarks

Both benchmarks are *simulators* with known potential outcomes, not downloaded
datasets — measuring causal accuracy (√PEHE, ITE error) requires both Y(A=1) and
Y(A=0) for the same patient, which no real observational dataset can supply.

| Benchmark | Module | Source model |
|---|---|---|
| Longitudinal SCM (heterogeneous effects, time-varying + hidden confounding) | `benchmarks/synthetic.py` | custom DAG-structured SCM |
| PK-PD tumour growth (chemo dose → tumour volume) | `benchmarks/cancer_simulation.py` | Geng et al. 2017 / CRN / Causal Transformer |

## Experiments

Reproducible studies backing the paper's tables:

```bash
python experiments/run_synthetic.py    # effect recovery, hidden-confounding sweep, discovery/calibration/generative
python experiments/run_cancer_sim.py   # tumour-growth recovery vs baselines + hidden-confounding sweep
```

On the tumour-growth benchmark (true ATE ≈ −0.54), CausalTwin's g-computation
recovers the effect far better than baselines that adjust for observed covariates
only:

| Method | ε_ATE | √PEHE |
|---|---|---|
| **CausalTwin (g-computation)** | **0.19** | **0.85** |
| Linear S-learner | 0.59 | 1.02 |
| Naive difference-in-means | 4.21 | — |

## Tests

```bash
pytest tests/        # correctness gates: DAG-respect, do()-surgery, g-comp recovers ATE,
                     # transition-alignment regression, oracle-counterfactual contract,
                     # eval-metric checks  (18 gates)
```

## Status

Implemented and tested: discovery, modular SCM + `do()`, g-computation + uncertainty,
deconfounder, the full evaluation suite, the improved synthetic benchmark, and the
**CRN tumour-growth benchmark with baseline comparators** (naive, linear S-learner).
**Planned** (see `ARCHITECTURE.md`): further external benchmarks (IHDP, ACIC) and
neural baseline wrappers (CRN, G-Net, Causal Transformer, CEVAE) for head-to-head
comparison.
