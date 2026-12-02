"""
End-to-end CausalTwin orchestrator (rewired).

Pipeline (corrected):
    1. Dynamic causal discovery  -> intra/inter adjacency  (causal_discovery.py)
    2. DAG-structured neural SCM  -> structural equations    (scm.py)
       [optional] treatment-only deconfounder substitutes Z  (confounder_inference.py)
    3. g-computation sampling     -> counterfactuals + CATE   (sampling.py)

The latent-confounder stage is *optional* and off by default: under sequential
ignorability the g-formula identifies the interventional distribution without a
latent (G-Net, Li et al. 2021). When ``confounding='deconfounder'`` a corrected
time-series deconfounder (Bica et al. 2020) appends a substitute confounder.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from .causal_discovery import DynamicCausalDiscoverer
from .sampling import TrajectorySampler
from .scm import ModularSCM
from .schema import VariableSchema

# Printed once per process. CausalTwin is a research / decision-support tool and
# must not be presented as giving medical advice (see EASY.md and README).
_RESEARCH_USE_NOTICE = (
    "\n"
    "  ┌────────────────────────────────────────────────────────────────────┐\n"
    "  │  CausalTwin — RESEARCH & DECISION-SUPPORT USE ONLY.                  │\n"
    "  │  Outputs are statistical ESTIMATES from data and can be wrong.       │\n"
    "  │  This tool does NOT provide medical advice, diagnosis, or treatment  │\n"
    "  │  recommendations and is NOT a substitute for a licensed clinician.   │\n"
    "  │  Any clinical decision must be made by a qualified human.            │\n"
    "  └────────────────────────────────────────────────────────────────────┘\n"
)
_notice_shown = False


def _show_research_notice():
    """Print the research-use notice once per process (suppressible)."""
    global _notice_shown
    if _notice_shown:
        return
    # Allow opt-out for batch jobs / clean logs: CAUSALTWIN_SUPPRESS_NOTICE=1
    if os.environ.get("CAUSALTWIN_SUPPRESS_NOTICE", "") not in ("", "0", "false", "False"):
        _notice_shown = True
        return
    print(_RESEARCH_USE_NOTICE)
    _notice_shown = True


class CausalTwin:
    """Generative patient digital-twin framework with valid interventions.

    NOTE: research / decision-support tool only — not medical advice. A
    "research use only" notice is printed once per process on first instantiation
    (suppress with the env var ``CAUSALTWIN_SUPPRESS_NOTICE=1``).
    """

    def __init__(self, config: Optional[Dict] = None):
        _show_research_notice()
        self.config = config or {}
        self.schema: Optional[VariableSchema] = None
        self.discovery: Optional[Dict] = None
        self.ensemble: List[ModularSCM] = []
        self.sampler: Optional[TrajectorySampler] = None

    # ------------------------------------------------------------------
    def fit(
        self,
        data: torch.Tensor,
        schema: VariableSchema,
        known_edges: Optional[List[Tuple[int, int]]] = None,
        verbose: bool = True,
    ) -> "CausalTwin":
        """Train end-to-end on observational trajectories.

        Args:
            data: (n_samples, n_timesteps, n_features).
            schema: variable schema describing column roles (required).
            known_edges: optional forced contemporaneous edges (domain knowledge).
        """
        if not isinstance(schema, VariableSchema):
            raise TypeError("schema must be a VariableSchema (see causaltwin.schema)")
        self.schema = schema
        if isinstance(data, np.ndarray):
            data = torch.from_numpy(data).float()

        # Stage 1: discovery
        if verbose:
            print("=" * 56 + "\nSTAGE 1: DYNAMIC CAUSAL DISCOVERY\n" + "=" * 56)
        disc = DynamicCausalDiscoverer(
            max_lag=self.config.get("max_lag", 1),
            allow_intra_within_tier=self.config.get("allow_intra_within_tier", False),
        )
        # allow caller to bypass discovery with a known adjacency
        if "intra_adj" in self.config and "inter_adj" in self.config:
            self.discovery = {
                "intra_adj": np.asarray(self.config["intra_adj"]),
                "inter_adj": np.asarray(self.config["inter_adj"]),
            }
            if verbose:
                print("  (using caller-provided adjacency)")
        else:
            self.discovery = disc.fit(data, schema=schema, known_edges=known_edges, verbose=verbose)

        # Stage 2: SCM (ensemble for epistemic uncertainty)
        if verbose:
            print("=" * 56 + "\nSTAGE 2: DAG-STRUCTURED SCM\n" + "=" * 56)
        n_ensemble = int(self.config.get("n_ensemble", 1))
        hidden_dim = int(self.config.get("hidden_dim", 64))
        dropout = float(self.config.get("dropout", 0.0))
        epochs = int(self.config.get("epochs", 100))
        lr = float(self.config.get("lr", 5e-3))
        base_seed = int(self.config.get("seed", 0))
        self.ensemble = []
        for m in range(n_ensemble):
            torch.manual_seed(base_seed + m)
            scm = ModularSCM(
                schema,
                self.discovery["intra_adj"],
                self.discovery["inter_adj"],
                hidden_dim=hidden_dim,
                dropout=dropout,
            )
            scm.fit(data, epochs=epochs, lr=lr, batch_size=self.config.get("batch_size", 64), verbose=verbose and m == 0)
            self.ensemble.append(scm)

        # Stage 3: sampler
        self.sampler = TrajectorySampler(self.ensemble)
        if verbose:
            print("✓ CausalTwin ready (ensemble size %d)" % n_ensemble)
        return self

    # ------------------------------------------------------------------
    def _check_fit(self):
        if self.sampler is None:
            raise RuntimeError("call fit() before inference")

    def estimate_cate(self, data: torch.Tensor, treat: float = 1.0, ctrl: float = 0.0) -> np.ndarray:
        """One-step CATE per (patient, timestep)."""
        self._check_fit()
        if isinstance(data, np.ndarray):
            data = torch.from_numpy(data).float()
        return self.sampler.interventional_effect(data, treat=treat, ctrl=ctrl)

    def estimate_ate(self, data: torch.Tensor, treat: float = 1.0, ctrl: float = 0.0) -> float:
        return float(self.estimate_cate(data, treat, ctrl).mean())

    def generate_twin(
        self,
        init_obs: torch.Tensor,
        horizon: int = 12,
        regime: Union[float, list] = 1.0,
        n_mc: int = 100,
    ) -> Dict:
        """g-computation rollout under a treatment regime, with uncertainty."""
        self._check_fit()
        return self.sampler.rollout(init_obs, horizon=horizon, regime=regime, n_mc=n_mc)

    def counterfactual_comparison(
        self,
        init_obs: torch.Tensor,
        horizon: int = 12,
        treat: Union[float, list] = 1.0,
        ctrl: Union[float, list] = 0.0,
        n_mc: int = 100,
    ) -> Dict:
        """Per-horizon counterfactual contrast between two regimes."""
        self._check_fit()
        return self.sampler.counterfactual_trajectory_effect(
            init_obs, horizon=horizon, treat_regime=treat, ctrl_regime=ctrl, n_mc=n_mc
        )

    # ------------------------------------------------------------------
    def save(self, path: str):
        self._check_fit()
        torch.save(
            {
                "config": self.config,
                "schema": self.schema,
                "discovery": self.discovery,
                "ensemble_state": [m.state_dict() for m in self.ensemble],
            },
            path,
        )

    def load(self, path: str) -> "CausalTwin":
        ckpt = torch.load(path, weights_only=False)
        self.config = ckpt["config"]
        self.schema = ckpt["schema"]
        self.discovery = ckpt["discovery"]
        self.ensemble = []
        for state in ckpt["ensemble_state"]:
            scm = ModularSCM(
                self.schema,
                self.discovery["intra_adj"],
                self.discovery["inter_adj"],
                hidden_dim=int(self.config.get("hidden_dim", 64)),
                dropout=float(self.config.get("dropout", 0.0)),
            )
            scm.load_state_dict(state)
            self.ensemble.append(scm)
        self.sampler = TrajectorySampler(self.ensemble)
        return self
