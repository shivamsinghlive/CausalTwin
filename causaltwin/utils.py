"""
Utility functions for CausalTwin
"""

import torch
import numpy as np
import networkx as nx
from typing import Dict, Tuple


def structural_hamming_distance(dag1: nx.DiGraph, dag2: nx.DiGraph) -> int:
    """
    Compute Structural Hamming Distance (SHD) between two DAGs

    SHD = number of edge additions/removals/reversals to transform dag1 → dag2

    Args:
        dag1: First directed acyclic graph
        dag2: Second directed acyclic graph

    Returns:
        Integer SHD (0 = identical, higher = more different)
    """
    if set(dag1.nodes) != set(dag2.nodes):
        raise ValueError("DAGs must have same node set")

    # Convert to adjacency matrices
    adj1 = nx.to_numpy_array(dag1, dtype=int)
    adj2 = nx.to_numpy_array(dag2, dtype=int)

    # Count differences
    # Missing edges in dag1
    missing = np.sum(np.logical_and(adj2 == 1, adj1 == 0))
    # Extra edges in dag1
    extra = np.sum(np.logical_and(adj1 == 1, adj2 == 0))
    # Reversed edges
    reversed_edges = np.sum(
        np.logical_and(adj1 == 1, adj2 == 1) &
        np.logical_and(adj1.T == 0, adj2.T == 0)
    )

    return missing + extra + reversed_edges


def normalize_data(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Z-score normalize data

    Args:
        data: (n_samples, ...) array

    Returns:
        (normalized_data, mean, std)
    """
    mean = data.mean(axis=0)
    std = data.std(axis=0)
    std[std == 0] = 1  # Avoid division by zero
    normalized = (data - mean) / std
    return normalized, mean, std


def denormalize_data(
    data: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray
) -> np.ndarray:
    """Reverse normalization"""
    return data * std + mean


def get_markov_blanket(dag: nx.DiGraph, node: int) -> set:
    """
    Get Markov blanket of a node

    Markov blanket = parents ∪ children ∪ co-parents (confounders)
    """
    parents = set(dag.predecessors(node))
    children = set(dag.successors(node))
    coparents = set()
    for child in children:
        coparents.update(dag.predecessors(child))
    coparents.discard(node)
    return parents | children | coparents


def topological_sort(dag: nx.DiGraph) -> list:
    """
    Topological sort of DAG (for ancestral sampling)

    Returns list of nodes in causal order (parents before children)
    """
    try:
        return list(nx.topological_sort(dag))
    except nx.NetworkXError:
        raise ValueError("Graph is not acyclic")


def is_valid_dag(dag: nx.DiGraph) -> bool:
    """Check if graph is a valid DAG (acyclic, no self-loops)"""
    return nx.is_directed_acyclic_graph(dag) and not nx.number_of_selfloops(dag) > 0


def create_example_dag(n_nodes: int = 5) -> nx.DiGraph:
    """
    Create a simple example DAG for testing

    Example (n=5):
    0 → 2 → 4
    1 → 3 → 4
    2 → 3
    """
    dag = nx.DiGraph()
    dag.add_nodes_from(range(n_nodes))

    # Add example edges
    edges = [(0, 2), (1, 3), (2, 4), (3, 4), (2, 3)]
    dag.add_edges_from(edges)

    return dag


def create_and_save_synthetic_data(
    n_samples: int = 1000,
    n_timesteps: int = 12,
    n_features: int = 10,
    causal_effect: float = -0.5,
    confounding_strength: float = 0.8,
    seed: int = 42,
    save_path: str = "./synthetic_data"
) -> Dict:
    """
    Create synthetic data AND SAVE TO CSV FILES

    Creates 3 CSV files:
    1. synthetic_data_full.csv - All data (long format)
    2. synthetic_data_summary.csv - Summary statistics
    3. synthetic_data_ground_truth.csv - True causal info
    """
    import os
    import pandas as pd

    # Create directory
    os.makedirs(save_path, exist_ok=True)

    # Generate data
    result = create_synthetic_data(
        n_samples, n_timesteps, n_features, causal_effect, confounding_strength, seed
    )

    data = result['data'].numpy()
    n_samples, n_timesteps, n_features = data.shape

    # ─────────────────────────────────────────────────────────────────
    # FILE 1: Full data (long format)
    # ─────────────────────────────────────────────────────────────────
    rows = []
    for patient_id in range(n_samples):
        for t in range(n_timesteps):
            row = {
                'patient_id': patient_id,
                'timestep': t,
            }
            # Add X features (patient covariates)
            for i in range(n_features - 3):
                row[f'X_{i}'] = data[patient_id, t, i]
            # Add A (treatment)
            row['A_treatment'] = int(data[patient_id, t, n_features - 2])
            # Add Y (outcome)
            row['Y_outcome'] = data[patient_id, t, n_features - 3]
            # Add U (hidden confounder)
            row['U_hidden'] = data[patient_id, t, n_features - 1]
            rows.append(row)

    df_full = pd.DataFrame(rows)
    full_path = os.path.join(save_path, "synthetic_data_full.csv")
    df_full.to_csv(full_path, index=False)
    print(f"\n✓ Saved: {full_path}")
    print(f"  Shape: {df_full.shape} rows × columns")
    print(f"  Columns: {list(df_full.columns)}")

    # ─────────────────────────────────────────────────────────────────
    # FILE 2: Summary statistics
    # ─────────────────────────────────────────────────────────────────
    summary_data = []

    # Overall statistics
    summary_data.append({
        'Metric': 'N Patients',
        'Value': n_samples,
        'Description': 'Number of patients in dataset'
    })
    summary_data.append({
        'Metric': 'N Timesteps',
        'Value': n_timesteps,
        'Description': 'Months of follow-up per patient'
    })
    summary_data.append({
        'Metric': 'Total Records',
        'Value': n_samples * n_timesteps,
        'Description': 'Total rows in data'
    })
    summary_data.append({
        'Metric': 'True Causal Effect',
        'Value': round(result['true_ate'], 4),
        'Description': 'TRUE treatment effect (what we\'re trying to find)'
    })
    summary_data.append({
        'Metric': 'Confounding Strength',
        'Value': confounding_strength,
        'Description': 'How strong is the hidden confounder?'
    })

    # Per-variable statistics
    for col in df_full.columns[2:]:  # Skip patient_id and timestep
        summary_data.append({
            'Metric': f'{col}_mean',
            'Value': round(df_full[col].mean(), 4),
            'Description': f'Mean value of {col}'
        })
        summary_data.append({
            'Metric': f'{col}_std',
            'Value': round(df_full[col].std(), 4),
            'Description': f'Std dev of {col}'
        })

    df_summary = pd.DataFrame(summary_data)
    summary_path = os.path.join(save_path, "synthetic_data_summary.csv")
    df_summary.to_csv(summary_path, index=False)
    print(f"\n✓ Saved: {summary_path}")

    # ─────────────────────────────────────────────────────────────────
    # FILE 3: Ground truth causal structure
    # ─────────────────────────────────────────────────────────────────
    ground_truth = [
        {'From': 'U_hidden', 'To': 'X_0', 'Type': 'Confounding', 'Description': 'Hidden severity affects patient characteristics'},
        {'From': 'U_hidden', 'To': 'A_treatment', 'Type': 'Confounding', 'Description': 'Hidden severity affects treatment choice'},
        {'From': 'X_0', 'To': 'Y_outcome', 'Type': 'Effect', 'Description': 'Patient characteristics affect outcome'},
        {'From': 'A_treatment', 'To': 'Y_outcome', 'Type': 'Causal', 'Description': 'TREATMENT EFFECT on outcome (this is what we want to find)'},
    ]

    df_truth = pd.DataFrame(ground_truth)
    truth_path = os.path.join(save_path, "synthetic_data_ground_truth.csv")
    df_truth.to_csv(truth_path, index=False)
    print(f"\n✓ Saved: {truth_path}")

    print(f"\n✓ All files saved to: {save_path}/")

    return result


def create_synthetic_data(
    n_samples: int = 1000,
    n_timesteps: int = 12,
    n_features: int = 10,
    causal_effect: float = -0.5,
    confounding_strength: float = 0.8,
    seed: int = 42
) -> Dict:
    """
    Create synthetic EHR data from known SCM

    Args:
        n_samples: Number of patient trajectories
        n_timesteps: Timesteps per trajectory
        n_features: Number of variables
        causal_effect: True treatment effect (for validation)
        confounding_strength: Strength of confounding
        seed: Random seed

    Returns:
        Dictionary with:
        - 'data': (n_samples, n_timesteps, n_features) tensor
        - 'true_dag': Ground truth DAG
        - 'true_ite': Individual treatment effects (for validation)
        - 'true_ate': Average treatment effect
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    data = []
    true_ite_list = []

    for patient_id in range(n_samples):
        # Unobserved confounder (latent)
        U = np.random.normal(0, 1)
        true_ite = causal_effect  # For now, constant

        trajectory = []

        for t in range(n_timesteps):
            # Confounder evolution
            U = 0.7 * U + 0.3 * np.random.normal(0, 1)

            # X: Patient covariates (influenced by U)
            X_t = np.random.normal(confounding_strength * U, 1.0, n_features - 3)

            # A: Treatment (confounded by X and U)
            prob_treatment = 1 / (1 + np.exp(-(np.sum(X_t) * 0.1 + U * 0.5)))
            A_t = np.random.binomial(1, prob_treatment)

            # Y: Outcome (causal effect + confounding)
            Y_t = (
                np.sum(X_t) * 0.1 +  # Confounder direct effect
                causal_effect * A_t +  # CAUSAL EFFECT
                U * confounding_strength +  # Confounder effect
                np.random.normal(0, 0.5)  # Noise
            )

            # Combine features
            features = np.concatenate([X_t, [A_t, Y_t, U]])
            trajectory.append(features)

        data.append(np.array(trajectory))
        true_ite_list.append(causal_effect)

    data = np.array(data)  # (n_samples, n_timesteps, n_features)

    # Create simple ground truth DAG
    # U → X, U → A, X → Y, A → Y
    true_dag = nx.DiGraph()
    true_dag.add_nodes_from(range(n_features))
    true_dag.add_edges_from([
        (n_features - 1, 0),  # U → X
        (n_features - 1, n_features - 2),  # U → A
        (0, n_features - 3),  # X → Y
        (n_features - 2, n_features - 3),  # A → Y
    ])

    return {
        'data': torch.from_numpy(data).float(),
        'true_dag': true_dag,
        'true_ite': np.array(true_ite_list),
        'true_ate': np.mean(true_ite_list),
        'causal_effect': causal_effect,
    }
