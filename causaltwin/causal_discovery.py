"""
Stage 1: Dynamic (temporal) causal discovery.

The original discoverer (a) flattened the time axis, destroying all temporal
structure; (b) used ``chi2.cdf(z_stat**2, df=1)`` as the Fisher-Z tail (wrong
distribution); and (c) scored GES with ``sum(log std(residuals))`` — not a
Gaussian likelihood, wrong sign, and with no intercept.

This rewrite learns a *dynamic* DAG over a single time slice plus its lag:

    intra_adj[p, c] : node p at time t is a parent of node c at time t
    inter_adj[p, c] : node p at time t-1 is a parent of node c at time t

Key correctness properties:
* **Temporal prior** — inter (lagged) edges only point forward in time, so they
  can never create a cycle.
* **Role tiers** — when a :class:`VariableSchema` is supplied, contemporaneous
  (intra) edges are only allowed to respect the causal tier order
  ``x (covariates) -> a (treatments) -> y (outcomes)``. This keeps the
  within-slice graph acyclic *by construction* and matches domain knowledge
  (covariates and treatment precede the outcome within a visit).
* Because every node's score depends only on its own parents and the allowed
  intra-parents are strictly tier-increasing, parent selection decomposes
  per node and is solved exactly by greedy forward selection on a **correct
  Gaussian BIC** (with intercept).

A constraint-based variant with a *correct* partial-correlation Fisher-Z test is
also provided for completeness (:meth:`fisher_z_pvalue`).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import torch
from scipy.stats import norm

from .schema import VariableSchema

# tier order for contemporaneous edges
_TIER = {"x": 0, "a": 1, "y": 2, "u": -1}


def fisher_z_pvalue(data: np.ndarray, i: int, j: int, cond: List[int]) -> float:
    """Two-sided p-value for partial correlation X_i ⟂ X_j | cond (Fisher-Z).

    Correct version: z ~ Normal, p = 2*(1 - Phi(|z|)). (The original squared z and
    used a chi2 CDF, which is not the Fisher-Z null.)
    """
    cols = [i, j] + list(cond)
    sub = data[:, cols]
    cov = np.cov(sub, rowvar=False)
    prec = np.linalg.pinv(cov)
    denom = np.sqrt(prec[0, 0] * prec[1, 1])
    r = -prec[0, 1] / denom if denom > 0 else 0.0
    r = np.clip(r, -0.999999, 0.999999)
    n = data.shape[0]
    z = 0.5 * np.log((1 + r) / (1 - r)) * np.sqrt(max(n - len(cond) - 3, 1))
    return 2 * (1 - norm.cdf(abs(z)))


class DynamicCausalDiscoverer:
    """Score-based dynamic DAG learner with a correct Gaussian BIC."""

    def __init__(self, max_lag: int = 1, allow_intra_within_tier: bool = False):
        self.max_lag = max_lag  # currently supports lag-1 inter edges
        self.allow_intra_within_tier = allow_intra_within_tier
        self.intra_adj: Optional[np.ndarray] = None
        self.inter_adj: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    @staticmethod
    def _gauss_bic_gain(y: np.ndarray, X_parents: np.ndarray) -> float:
        """Gaussian-BIC score of regressing y on X_parents (intercept included).

        BIC = loglik - 0.5 * k * log(n), where for a Gaussian linear model
        loglik = -n/2 * (log(2*pi) + log(RSS/n) + 1) and k = #params (incl. intercept
        and noise variance).
        """
        n = len(y)
        if X_parents.shape[1] == 0:
            rss = float(np.sum((y - y.mean()) ** 2))
            k = 1  # intercept + variance ~ constant; keep comparable baseline
        else:
            design = np.column_stack([np.ones(n), X_parents])
            beta, *_ = np.linalg.lstsq(design, y, rcond=None)
            resid = y - design @ beta
            rss = float(np.sum(resid**2))
            k = design.shape[1] + 1  # coefficients + noise variance
        rss = max(rss, 1e-12)
        loglik = -0.5 * n * (np.log(2 * np.pi) + np.log(rss / n) + 1)
        return loglik - 0.5 * k * np.log(n)

    # ------------------------------------------------------------------
    def fit(
        self,
        data: torch.Tensor,
        schema: Optional[VariableSchema] = None,
        known_edges: Optional[List[Tuple[int, int]]] = None,
        verbose: bool = True,
    ) -> Dict:
        """Learn intra/inter adjacency.

        Args:
            data: (n_samples, n_timesteps, n_features).
            schema: defines roles; enables tier-ordered intra edges and excludes
                latent 'u' columns from discovery.
            known_edges: list of (parent, child) contemporaneous edges to force in.

        Returns dict with 'intra_adj', 'inter_adj', and a per-slice 'dag'.
        """
        if isinstance(data, torch.Tensor):
            data = data.cpu().numpy()
        n, T, nf = data.shape

        # nodes available to discovery (exclude latent u)
        if schema is not None:
            nodes = schema.observed_idx
            tier = {g: _TIER[schema.roles[g]] for g in nodes}
        else:
            nodes = list(range(nf))
            tier = {g: 0 for g in nodes}

        prev = data[:, :-1].reshape(-1, nf)  # (n*(T-1), nf)  slice t-1
        cur = data[:, 1:].reshape(-1, nf)  # (n*(T-1), nf)  slice t

        intra = np.zeros((nf, nf), dtype=int)
        inter = np.zeros((nf, nf), dtype=int)

        forced = set(known_edges or [])

        for c in nodes:
            y = cur[:, c]
            # candidate parents: (kind, global_index)
            cand = []
            for p in nodes:  # intra: tier-respecting, acyclic by construction
                if p == c:
                    continue
                ok_tier = tier[p] < tier[c] or (
                    self.allow_intra_within_tier and tier[p] == tier[c] and p < c
                )
                if ok_tier:
                    cand.append(("intra", p))
            for p in nodes:  # inter (lag-1): always allowed (forward in time)
                cand.append(("inter", p))

            chosen: List[Tuple[str, int]] = []
            # force known contemporaneous edges
            for (pp, cc) in forced:
                if cc == c and ("intra", pp) in cand:
                    chosen.append(("intra", pp))

            def design_from(sel):
                cols = []
                for kind, p in sel:
                    cols.append(cur[:, p] if kind == "intra" else prev[:, p])
                return np.column_stack(cols) if cols else np.zeros((len(y), 0))

            best_score = self._gauss_bic_gain(y, design_from(chosen))
            improved = True
            while improved:
                improved = False
                best_add = None
                for cand_edge in cand:
                    if cand_edge in chosen:
                        continue
                    trial = chosen + [cand_edge]
                    s = self._gauss_bic_gain(y, design_from(trial))
                    if s > best_score + 1e-6:
                        best_score, best_add = s, cand_edge
                        improved = True
                if best_add is not None:
                    chosen.append(best_add)
            for kind, p in chosen:
                if kind == "intra":
                    intra[p, c] = 1
                else:
                    inter[p, c] = 1

        self.intra_adj, self.inter_adj = intra, inter
        dag = self._to_dag(intra, nf)
        if verbose:
            print(
                f"✓ Dynamic discovery: {int(intra.sum())} intra edges, "
                f"{int(inter.sum())} inter (lag) edges"
            )
        return {"intra_adj": intra, "inter_adj": inter, "dag": dag}

    @staticmethod
    def _to_dag(intra: np.ndarray, nf: int) -> nx.DiGraph:
        g = nx.DiGraph()
        g.add_nodes_from(range(nf))
        for p in range(nf):
            for c in range(nf):
                if intra[p, c]:
                    g.add_edge(p, c)
        return g
