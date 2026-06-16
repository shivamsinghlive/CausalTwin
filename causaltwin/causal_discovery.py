"""
Stage 1: Causal Discovery
Learn causal structure from observational data
"""

import torch
import numpy as np
import networkx as nx
from typing import Optional
from scipy.stats import chi2


class CausalDiscoverer:
    """
    Discover causal structure using constraint-based or score-based methods
    """

    def __init__(self, method: str = 'pc', significance_level: float = 0.05):
        """
        Args:
            method: 'pc' (constraint-based) or 'ges' (score-based)
            significance_level: α for conditional independence tests
        """
        self.method = method
        self.significance_level = significance_level
        self.dag = None

    def fit(self, data: torch.Tensor, known_edges: Optional[list] = None) -> nx.DiGraph:
        """
        Learn causal DAG from observational data

        Args:
            data: (n_samples, n_timesteps, n_features)
            known_edges: List of (parent, child) tuples representing known causal relationships

        Returns:
            nx.DiGraph: Directed acyclic graph
        """
        # Convert to numpy
        if isinstance(data, torch.Tensor):
            data = data.cpu().numpy()

        # Reshape to (n_samples, n_features) by flattening time
        n_samples, n_timesteps, n_features = data.shape
        data_flat = data.reshape(n_samples * n_timesteps, n_features)

        print(f"Discovering causal structure from {data_flat.shape[0]} samples...")

        if self.method == 'pc':
            self.dag = self._pc_algorithm(data_flat)
        elif self.method == 'ges':
            self.dag = self._ges_algorithm(data_flat)
        else:
            raise ValueError(f"Unknown method: {self.method}")

        # Add known edges from domain knowledge
        if known_edges:
            print(f"  Adding domain knowledge: {len(known_edges)} known edges")
            for parent, child in known_edges:
                self.dag.add_edge(parent, child)
                print(f"    ✓ Added edge {parent} → {child}")

        return self.dag

    def _pc_algorithm(self, data: np.ndarray) -> nx.DiGraph:
        """
        PC Algorithm: Constraint-based causal discovery

        1. Build complete undirected graph
        2. Iteratively remove edges where conditioning sets create independence
        3. Perform v-structure detection
        """
        n_vars = data.shape[1]

        # Start with complete undirected graph
        edges = [(i, j) for i in range(n_vars) for j in range(i+1, n_vars)]
        skeleton = {i: set(range(n_vars)) - {i} for i in range(n_vars)}
        sep_sets = {(i, j): set() for i in range(n_vars) for j in range(n_vars)}

        # Phase 1: Remove edges
        print("  Phase 1: Learning skeleton...")
        for depth in range(n_vars - 1):
            for i in range(n_vars):
                neighbors = list(skeleton[i])
                for j in neighbors:
                    # Try all conditioning sets of size `depth`
                    potential_separators = skeleton[i] - {j}

                    if len(potential_separators) < depth:
                        continue

                    for sep_set in self._combinations(potential_separators, depth):
                        if self._conditional_independence_test(data, i, j, sep_set):
                            # Remove edge i-j
                            skeleton[i].discard(j)
                            skeleton[j].discard(i)
                            sep_sets[(i, j)] = sep_set
                            sep_sets[(j, i)] = sep_set
                            break

        # Phase 2: Orient edges (v-structures)
        print("  Phase 2: Orienting edges...")
        dag = nx.DiGraph()
        dag.add_nodes_from(range(n_vars))

        # Add undirected edges
        for i in range(n_vars):
            for j in skeleton[i]:
                if i < j:
                    dag.add_edge(i, j)

        # Orient v-structures
        for i in range(n_vars):
            for j in skeleton[i]:
                for k in skeleton[j]:
                    if i != k and k not in skeleton[i]:
                        # i -> j <- k (v-structure)
                        if dag.has_edge(j, i):
                            dag.remove_edge(j, i)
                            dag.add_edge(i, j)
                        if dag.has_edge(j, k):
                            dag.remove_edge(j, k)
                            dag.add_edge(k, j)

        print(f"  ✓ Found {len(dag.edges)} edges")
        return dag

    def _ges_algorithm(self, data: np.ndarray) -> nx.DiGraph:
        """
        Greedy Equivalence Search: Score-based causal discovery

        Greedily search DAG space, adding/removing edges based on BIC score
        """
        n_vars = data.shape[1]

        # Start with empty DAG
        current_dag = nx.DiGraph()
        current_dag.add_nodes_from(range(n_vars))
        current_score = self._bic_score(data, current_dag)

        print(f"  Initial BIC score: {current_score:.2f}")

        improved = True
        iteration = 0
        while improved:
            improved = False
            iteration += 1

            # Forward phase: try adding edges
            for i in range(n_vars):
                for j in range(n_vars):
                    if i != j and not current_dag.has_edge(i, j):
                        # Try adding i -> j
                        test_dag = current_dag.copy()
                        test_dag.add_edge(i, j)

                        if nx.is_directed_acyclic_graph(test_dag):
                            test_score = self._bic_score(data, test_dag)
                            if test_score > current_score:
                                current_dag = test_dag
                                current_score = test_score
                                improved = True
                                print(f"  [Iter {iteration}] Added edge {i}->{j}, "
                                      f"BIC: {current_score:.2f}")

            # Backward phase: try removing edges
            for i, j in list(current_dag.edges):
                test_dag = current_dag.copy()
                test_dag.remove_edge(i, j)
                test_score = self._bic_score(data, test_dag)
                if test_score > current_score:
                    current_dag = test_dag
                    current_score = test_score
                    improved = True
                    print(f"  [Iter {iteration}] Removed edge {i}->{j}, "
                          f"BIC: {current_score:.2f}")

        print(f"  ✓ Converged in {iteration} iterations")
        print(f"  Final BIC: {current_score:.2f}, edges: {len(current_dag.edges)}")
        return current_dag

    def _conditional_independence_test(
        self,
        data: np.ndarray,
        i: int,
        j: int,
        condition_set: set
    ) -> bool:
        """
        Test: X_i ⊥ X_j | condition_set

        Uses partial correlation test (Fisher Z-test)
        """
        # Simple implementation: compute partial correlation
        if len(condition_set) == 0:
            # Marginal correlation
            corr = np.corrcoef(data[:, i], data[:, j])[0, 1]
        else:
            # Partial correlation (simplified)
            # Full implementation would use more robust methods
            condition_cols = list(condition_set)
            X = data[:, [i, j] + condition_cols]

            # Compute precision matrix
            inv_cov = np.linalg.pinv(np.cov(X.T))
            corr = -inv_cov[0, 1] / np.sqrt(inv_cov[0, 0] * inv_cov[1, 1])

        # Fisher Z-test
        n = data.shape[0]
        z_stat = 0.5 * np.log((1 + corr) / (1 - corr + 1e-10)) * np.sqrt(n - len(condition_set) - 3)
        p_value = 2 * (1 - chi2.cdf(z_stat**2, df=1))

        return p_value > self.significance_level

    def _bic_score(self, data: np.ndarray, dag: nx.DiGraph) -> float:
        """
        Compute BIC score for a DAG

        BIC = LL - (k/2) * log(n)

        LL: log-likelihood under DAG
        k: number of parameters
        n: sample size
        """
        n, p = data.shape
        ll = 0
        k_total = 0

        for j in range(p):
            parents = list(dag.predecessors(j))
            if len(parents) == 0:
                # No parents: just fit univariate Gaussian
                ll += np.sum(np.log(np.std(data[:, j]) + 1e-10))
                k_total += 1
            else:
                # Fit linear regression: X_j ~ f(parents)
                X = data[:, parents]
                y = data[:, j]
                beta = np.linalg.lstsq(X, y, rcond=None)[0]
                residuals = y - X @ beta
                ll += np.sum(np.log(np.std(residuals) + 1e-10))
                k_total += len(parents) + 1  # weights + bias

        bic = ll - 0.5 * k_total * np.log(n)
        return bic

    @staticmethod
    def _combinations(items, r):
        """Generate r-combinations of items"""
        if r == 0:
            yield []
        elif len(items) >= r:
            items_list = list(items)
            for i, item in enumerate(items_list):
                for combo in CausalDiscoverer._combinations(items_list[i+1:], r-1):
                    yield [item] + combo
