"""
Variable schema for CausalTwin.

The original code identified treatment / outcome / covariates by hard-coded
positions (``data[..., -3:-2]`` for A, ``-2:-1`` for Y, etc.). That coupling was
fragile and silently disagreed between modules (e.g. the CSV exporter swapped A
and Y). ``VariableSchema`` makes the layout of a feature vector explicit and is
threaded through discovery, the SCM, sampling and evaluation so every stage reads
the same definition of "which column is the treatment".

A trajectory tensor has shape ``(n_samples, n_timesteps, n_features)``. The schema
names each of the ``n_features`` columns and assigns it a causal role:

    role == "x"  -> observed covariate (endogenous, modelled)
    role == "a"  -> treatment / action  (intervened upon by do())
    role == "y"  -> outcome             (endogenous, modelled, the target)
    role == "u"  -> latent / unobserved confounder. Present in *oracle* synthetic
                    data for evaluation only; a model must never read these columns
                    unless ``hidden_confounding=False`` exposes them as covariates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import numpy as np

ROLES = ("x", "a", "y", "u")


@dataclass(frozen=True)
class VariableSchema:
    """Describes the column layout of a feature vector.

    Args:
        names: column name per feature, length == n_features.
        roles: causal role per feature, each one of ``ROLES``.
    """

    names: Tuple[str, ...]
    roles: Tuple[str, ...]

    def __post_init__(self):
        if len(self.names) != len(self.roles):
            raise ValueError(
                f"names ({len(self.names)}) and roles ({len(self.roles)}) length mismatch"
            )
        bad = sorted(set(self.roles) - set(ROLES))
        if bad:
            raise ValueError(f"unknown role(s) {bad}; allowed roles are {ROLES}")
        if "y" not in self.roles:
            raise ValueError("schema must define at least one outcome ('y') column")
        if "a" not in self.roles:
            raise ValueError("schema must define at least one treatment ('a') column")

    # -- index accessors ---------------------------------------------------
    def _idx(self, role: str) -> List[int]:
        return [i for i, r in enumerate(self.roles) if r == role]

    @property
    def n_features(self) -> int:
        return len(self.names)

    @property
    def x_idx(self) -> List[int]:
        return self._idx("x")

    @property
    def a_idx(self) -> List[int]:
        return self._idx("a")

    @property
    def y_idx(self) -> List[int]:
        return self._idx("y")

    @property
    def u_idx(self) -> List[int]:
        return self._idx("u")

    @property
    def dim_x(self) -> int:
        return len(self.x_idx)

    @property
    def dim_a(self) -> int:
        return len(self.a_idx)

    @property
    def dim_y(self) -> int:
        return len(self.y_idx)

    @property
    def dim_u(self) -> int:
        return len(self.u_idx)

    @property
    def observed_idx(self) -> List[int]:
        """Columns a model is allowed to see (everything except latent U)."""
        return [i for i, r in enumerate(self.roles) if r != "u"]

    # -- helpers -----------------------------------------------------------
    def select(self, data, role: str):
        """Return the columns of ``data`` (..., n_features) for a given role.

        Works for numpy arrays and torch tensors via ``...`` indexing.
        """
        idx = self._idx(role)
        return data[..., idx]

    def label(self, i: int) -> str:
        return f"{self.names[i]}[{self.roles[i]}]"

    def describe(self) -> str:
        return ", ".join(self.label(i) for i in range(self.n_features))

    @classmethod
    def from_layout(
        cls,
        n_covariates: int,
        n_treatments: int = 1,
        n_outcomes: int = 1,
        n_latent: int = 0,
        *,
        order: Sequence[str] = ("x", "a", "y", "u"),
    ) -> "VariableSchema":
        """Build a schema from counts, laid out in ``order``.

        Default order ``[X..., A..., Y..., U...]`` matches the synthetic generator.
        """
        counts = {"x": n_covariates, "a": n_treatments, "y": n_outcomes, "u": n_latent}
        names: List[str] = []
        roles: List[str] = []
        for role in order:
            for k in range(counts[role]):
                names.append(f"{role.upper()}_{k}")
                roles.append(role)
        return cls(names=tuple(names), roles=tuple(roles))
