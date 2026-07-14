"""
Stage 3: Modular DAG-structured Structural Causal Model.

The original SCM stored the discovered DAG but never used it: it was a black-box
MLP on ``concat([x, a, z])`` and ``causal_consistency_loss`` returned ``0.0``. This
rewrite makes the DAG *load-bearing*. Following the deep-SCM construction
(Pawlowski et al., NeurIPS 2020) and Pearl's truncated factorization (Pearl 2009),
the generative model factorizes as ``prod_v p(v | pa(v))`` where ``pa(v)`` is read
directly from the discovered dynamic DAG. Each endogenous node has its own neural
structural equation that takes *only its parents* as input, so a node cannot depend
on a non-ancestor by construction (no soft penalty needed).

Time is handled with two adjacency matrices over the schema's columns:
    intra_adj[p, c] == 1  : node p at time t is a parent of node c at time t
    inter_adj[p, c] == 1  : node p at time t-1 is a parent of node c at time t

Endogenous nodes (roles 'x', 'y') get structural equations; treatment nodes
(role 'a') are *inputs* — observed during fitting, set by the policy/``do`` at
rollout. Latent 'u' columns are excluded from the model entirely (the model only
operates over ``schema.observed_idx``).

Interventions ``do(A_t = a)`` are exact graph surgery: the node's value is
overwritten and its incoming edges are severed before descendants are computed.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from .schema import VariableSchema


class _NodeEquation(nn.Module):
    """Neural structural equation for a single scalar node: parents -> (mu, log_sigma)."""

    def __init__(self, n_parents: int, hidden_dim: int = 32, dropout: float = 0.0):
        super().__init__()
        self.n_parents = n_parents
        # A node with no parents is a root: learn an unconditional (mu, log_sigma).
        if n_parents == 0:
            self.mu = nn.Parameter(torch.zeros(1))
            self.log_sigma = nn.Parameter(torch.zeros(1))
            self.body = None
        else:
            self.body = nn.Sequential(
                nn.Linear(n_parents, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.head_mu = nn.Linear(hidden_dim, 1)
            self.head_logsig = nn.Linear(hidden_dim, 1)

    def forward(self, parents: torch.Tensor) -> tuple:
        # parents: (B, n_parents)
        if self.body is None:
            B = parents.shape[0]
            mu = self.mu.expand(B, 1)
            log_sigma = self.log_sigma.expand(B, 1)
            return mu, log_sigma
        h = self.body(parents)
        return self.head_mu(h), self.head_logsig(h)


class ModularSCM(nn.Module):
    """DAG-structured neural SCM over the observed columns of a schema."""

    def __init__(
        self,
        schema: VariableSchema,
        intra_adj: np.ndarray,
        inter_adj: np.ndarray,
        hidden_dim: int = 32,
        dropout: float = 0.0,
        log_sigma_floor: float = -4.0,
    ):
        super().__init__()
        self.schema = schema
        self.hidden_dim = hidden_dim
        self.log_sigma_floor = log_sigma_floor

        # Work in "observed-position" space (drop latent u columns).
        self.obs_idx = schema.observed_idx  # global -> observed mapping
        self.g2o = {g: o for o, g in enumerate(self.obs_idx)}
        self.n_obs = len(self.obs_idx)
        self.obs_roles = [schema.roles[g] for g in self.obs_idx]

        # Endogenous nodes (we generate these); input nodes (treatments) are given.
        self.endo_pos = [o for o, r in enumerate(self.obs_roles) if r in ("x", "y")]
        self.input_pos = [o for o, r in enumerate(self.obs_roles) if r == "a"]

        # Translate adjacency into observed-position parent lists.
        intra_o = self._to_obs(intra_adj)
        inter_o = self._to_obs(inter_adj)
        self.intra_parents: Dict[int, List[int]] = {
            c: sorted(np.where(intra_o[:, c] == 1)[0].tolist()) for c in self.endo_pos
        }
        self.inter_parents: Dict[int, List[int]] = {
            c: sorted(np.where(inter_o[:, c] == 1)[0].tolist()) for c in self.endo_pos
        }

        # Topological order of endogenous nodes wrt within-slice (intra) edges,
        # so contemporaneous parents are computed before their children.
        self.topo_endo = self._topo_order(intra_o)

        # One structural equation per endogenous node.
        self.equations = nn.ModuleDict()
        for c in self.endo_pos:
            n_par = len(self.intra_parents[c]) + len(self.inter_parents[c])
            self.equations[str(c)] = _NodeEquation(n_par, hidden_dim, dropout)

    # ------------------------------------------------------------------
    def _to_obs(self, adj_global: np.ndarray) -> np.ndarray:
        """Restrict a global (n_feat x n_feat) adjacency to observed positions."""
        adj = np.asarray(adj_global)
        out = np.zeros((self.n_obs, self.n_obs), dtype=int)
        for gp in self.obs_idx:
            for gc in self.obs_idx:
                if adj[gp, gc]:
                    out[self.g2o[gp], self.g2o[gc]] = 1
        return out

    def _topo_order(self, intra_o: np.ndarray) -> List[int]:
        g = nx.DiGraph()
        g.add_nodes_from(range(self.n_obs))
        for p in range(self.n_obs):
            for c in range(self.n_obs):
                if intra_o[p, c]:
                    g.add_edge(p, c)
        try:
            order = list(nx.topological_sort(g))
        except nx.NetworkXUnfeasible:
            # cycle in discovered intra-slice graph: fall back to index order
            order = list(range(self.n_obs))
        return [o for o in order if o in self.endo_pos]

    def _gather(self, c: int, cur: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        cols = []
        if self.intra_parents[c]:
            cols.append(cur[:, self.intra_parents[c]])
        if self.inter_parents[c]:
            cols.append(prev[:, self.inter_parents[c]])
        if not cols:
            return torch.zeros(cur.shape[0], 0, device=cur.device)
        return torch.cat(cols, dim=-1)

    # ------------------------------------------------------------------
    def step(
        self,
        prev_obs: torch.Tensor,
        inputs: torch.Tensor,
        teacher_cur: Optional[torch.Tensor] = None,
        do: Optional[Dict[int, torch.Tensor]] = None,
        sample: bool = True,
    ) -> tuple:
        """Advance one timestep.

        Args:
            prev_obs:   (B, n_obs) observed state at t-1 (in observed-position order).
            inputs:     (B, n_obs) values for treatment (input) nodes at t; non-input
                        columns are ignored.
            teacher_cur: (B, n_obs) true current slice. If given (training), parents are
                        read from these true values (teacher forcing for the g-formula
                        conditionals) and NO sampling noise is added to children.
            do:         optional {obs_pos: value(B,1)} interventions at t. The node is
                        overwritten and its incoming edges severed.
            sample:     add aleatoric noise to generated nodes (rollout). Ignored when
                        teacher_cur is provided.

        Returns:
            (cur, mu_dict, logsig_dict) where cur is (B, n_obs).
        """
        B = prev_obs.shape[0]
        do = do or {}
        cur = torch.zeros(B, self.n_obs, device=prev_obs.device)

        # treatments / inputs flow in directly
        for o in self.input_pos:
            cur[:, o] = inputs[:, o]
        # interventions override (any node, typically a treatment)
        for o, v in do.items():
            cur[:, o] = v.reshape(-1)

        # Parent source. Under teacher forcing parents are read from the true
        # current slice; but do() must still propagate, so we override the
        # intervened columns in the source too (otherwise descendants would read
        # the observed treatment instead of the intervened one).
        if teacher_cur is not None:
            src = teacher_cur.clone()
            for o, v in do.items():
                src[:, o] = v.reshape(-1)
        else:
            src = cur
        mu_dict, logsig_dict = {}, {}
        for c in self.topo_endo:
            if c in do:
                continue  # value fixed by intervention; equation severed
            parents = self._gather(c, src, prev_obs)
            mu, logsig = self.equations[str(c)](parents)
            logsig = torch.clamp(logsig, min=self.log_sigma_floor)
            mu_dict[c], logsig_dict[c] = mu, logsig
            if teacher_cur is None:
                val = mu
                if sample:
                    val = val + torch.exp(logsig) * torch.randn_like(mu)
                cur[:, c : c + 1] = val
        return cur, mu_dict, logsig_dict

    # ------------------------------------------------------------------
    def _to_obs_tensor(self, data: torch.Tensor) -> torch.Tensor:
        """(.., n_feat) -> (.., n_obs) selecting observed columns."""
        return data[..., self.obs_idx]

    def fit(
        self,
        data: torch.Tensor,
        epochs: int = 100,
        batch_size: int = 64,
        lr: float = 1e-3,
        device: str = "cpu",
        verbose: bool = True,
    ) -> list:
        """Fit the structural-equation conditionals on one-step transitions.

        Maximises the Gaussian log-likelihood of each endogenous node given its
        parents (teacher forcing), i.e. fits the g-formula conditionals.
        """
        self.to(device)
        if isinstance(data, np.ndarray):
            data = torch.from_numpy(data).float()
        data = data.to(device)
        n, T, _ = data.shape
        obs = self._to_obs_tensor(data)  # (n, T, n_obs)

        prev = obs[:, :-1].reshape(-1, self.n_obs)  # (n*(T-1), n_obs)
        cur = obs[:, 1:].reshape(-1, self.n_obs)
        ds = TensorDataset(prev, cur)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
        opt = optim.Adam(self.parameters(), lr=lr)

        endo = self.endo_pos
        losses = []
        self.train()
        for epoch in range(epochs):
            tot = 0.0
            for b_prev, b_cur in loader:
                _, mu_d, logsig_d = self.step(b_prev, b_cur, teacher_cur=b_cur)
                nll = 0.0
                for c in endo:
                    if c not in mu_d:
                        continue
                    target = b_cur[:, c : c + 1]
                    mu, logsig = mu_d[c], logsig_d[c]
                    # Gaussian NLL: 0.5*((y-mu)/sigma)^2 + log sigma
                    nll = nll + torch.mean(
                        0.5 * ((target - mu) * torch.exp(-logsig)) ** 2 + logsig
                    )
                opt.zero_grad()
                nll.backward()
                opt.step()
                tot += float(nll.detach())
            tot /= len(loader)
            losses.append(tot)
            if verbose and (epoch + 1) % max(1, epochs // 10) == 0:
                print(f"  Epoch {epoch+1}/{epochs}: NLL = {tot:.4f}")
        return losses
