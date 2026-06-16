"""
Main CausalTwin class orchestrating all 4 stages
"""

import torch
import numpy as np
from typing import Dict, Tuple, Optional
from .causal_discovery import CausalDiscoverer
from .confounder_inference import ConfoundingEncoder
from .scm import StructuralCausalModel
from .sampling import TrajectorySampler


class CausalTwin:
    """
    Generative Patient Digital Twin Framework

    Generates complete, causally valid synthetic patient trajectories
    capable of simulating treatment interventions.

    Pipeline:
    1. Causal Discovery: Learn causal DAG structure
    2. Latent Confounder Inference: Infer unobserved confounders (Z)
    3. Structural Causal Model: Learn generative functions (f_x, f_y, f_z)
    4. Interventional Sampling: Sample twins under counterfactual policies
    """

    def __init__(self, config: Dict):
        """
        Initialize CausalTwin framework

        Args:
            config: Configuration dictionary with keys:
                - discovery_method: 'pc' or 'ges'
                - latent_dim: dimension of latent confounder space
                - hidden_dim: hidden dimension for neural networks
                - lr: learning rate
                - epochs: training epochs
        """
        self.config = config

        # Stage 1: Causal Discovery
        self.causal_discoverer = None

        # Stage 2: Latent Confounder Inference
        self.confounder_encoder = None

        # Stage 3: Structural Causal Model
        self.scm = None

        # Stage 4: Interventional Sampling
        self.trajectory_sampler = None

        # Results storage
        self.dag = None
        self.z_posterior = None
        self.training_history = {}

    def fit(self, data: torch.Tensor, known_edges: Optional[list] = None) -> 'CausalTwin':
        """
        Train CausalTwin end-to-end on observational data

        Args:
            data: Tensor of shape (n_samples, n_timesteps, n_features)
                  Each row is a patient trajectory
            known_edges: Optional list of (parent, child) tuples for domain knowledge

        Returns:
            self for chaining
        """
        print("\n" + "="*60)
        print("STAGE 1: CAUSAL DISCOVERY")
        print("="*60)
        self._stage1_causal_discovery(data, known_edges)

        print("\n" + "="*60)
        print("STAGE 2: LATENT CONFOUNDER INFERENCE")
        print("="*60)
        self._stage2_confounder_inference(data)

        print("\n" + "="*60)
        print("STAGE 3: STRUCTURAL CAUSAL MODEL")
        print("="*60)
        self._stage3_scm_training(data)

        print("\n" + "="*60)
        print("STAGE 4: INTERVENTIONAL SAMPLING READY")
        print("="*60)
        self._stage4_sampling_init()

        return self

    def _stage1_causal_discovery(self, data: torch.Tensor, known_edges: Optional[list] = None):
        """
        Stage 1: Discover causal structure from observational data

        Identifies which variables causally influence which others
        Outputs: Directed Acyclic Graph (DAG)
        """
        print("Initializing causal discoverer...")
        self.causal_discoverer = CausalDiscoverer(
            method=self.config.get('discovery_method', 'pc'),
            significance_level=self.config.get('significance_level', 0.05)
        )

        print("Learning causal structure...")
        self.dag = self.causal_discoverer.fit(data, known_edges=known_edges)

        print(f"✓ Discovered DAG with {len(self.dag.nodes)} variables")
        print(f"  Edges: {len(self.dag.edges)}")

    def _stage2_confounder_inference(self, data: torch.Tensor):
        """
        Stage 2: Infer unobserved confounders

        Uses VAE to learn latent confounder distribution p(Z|X,A,Y)
        Outputs: Latent confounder representations
        """
        print("Initializing confounder encoder...")
        self.confounder_encoder = ConfoundingEncoder(
            input_dim=data.shape[-1],
            latent_dim=self.config.get('latent_dim', 3),
            hidden_dim=self.config.get('hidden_dim', 32),
            dag=self.dag
        )

        print("Training VAE to infer confounders...")
        self.z_posterior = self.confounder_encoder.fit(
            data,
            epochs=self.config.get('epochs', 100),
            batch_size=self.config.get('batch_size', 32),
            lr=self.config.get('lr', 1e-3)
        )

        print(f"✓ Learned latent confounder space (dim={self.config.get('latent_dim', 3)})")

    def _stage3_scm_training(self, data: torch.Tensor):
        """
        Stage 3: Learn Structural Causal Model

        Learns generative functions:
        - f_x: generates next patient covariates
        - f_y: generates next outcomes
        - f_z: evolves latent confounders

        Outputs: Trained SCM ready for sampling
        """
        print("Initializing SCM...")
        # Assume data layout: [X features ... | A | Y | optional latent]
        # For synthetic data: first (n-3) are X, then A, then Y, then latent U (ignored)
        n_features = data.shape[-1]
        dim_x = max(1, n_features - 3)  # All but the last 3 (A, Y, U)

        self.scm = StructuralCausalModel(
            dim_x=dim_x,  # Patient covariates
            dim_a=1,  # treatment is scalar for now
            dim_z=self.config.get('latent_dim', 3),
            dim_y=1,  # outcome is scalar
            hidden_dim=self.config.get('hidden_dim', 32),
            dag=self.dag
        )

        print("Training generative functions...")
        self.training_history['scm'] = self.scm.fit(
            data,
            z_posterior=self.z_posterior,
            epochs=self.config.get('epochs', 100),
            batch_size=self.config.get('batch_size', 32),
            lr=self.config.get('lr', 1e-3)
        )

        print(f"✓ Trained SCM (loss: {self.training_history['scm'][-1]:.4f})")

    def _stage4_sampling_init(self):
        """
        Stage 4: Initialize sampling engine

        Ready to generate counterfactual trajectories
        """
        print("Initializing trajectory sampler...")
        self.trajectory_sampler = TrajectorySampler(
            scm=self.scm,
            encoder=self.confounder_encoder,
            dag=self.dag
        )
        print("✓ Ready to generate digital twins")

    def generate_digital_twin(
        self,
        x_0: torch.Tensor,
        policy_fn,
        horizon: int = 12,
        n_samples: int = 100,
        return_uncertainty: bool = True
    ) -> Dict:
        """
        Generate counterfactual patient digital twins

        Args:
            x_0: Initial patient state (baseline covariates)
            policy_fn: Treatment policy function π(x, z, history) -> a
            horizon: Number of timesteps to simulate
            n_samples: Number of parallel trajectories
            return_uncertainty: Whether to return uncertainty estimates

        Returns:
            Dictionary with keys:
            - 'mean_trajectory': mean of generated twins
            - 'trajectories': all sampled trajectories
            - 'uncertainty': uncertainty bands
            - 'percentile_5': 5th percentile
            - 'percentile_95': 95th percentile
        """
        assert self.scm is not None, "Must call fit() before generating twins"

        trajectories, uncertainties = self.trajectory_sampler.sample(
            x_0=x_0,
            policy=policy_fn,
            horizon=horizon,
            n_samples=n_samples
        )

        result = {
            'mean_trajectory': trajectories.mean(dim=0),
            'trajectories': trajectories,
            'uncertainty': uncertainties.mean(dim=0) if return_uncertainty else None,
            'percentile_5': torch.quantile(trajectories, 0.05, dim=0),
            'percentile_95': torch.quantile(trajectories, 0.95, dim=0),
        }

        return result

    def counterfactual_comparison(
        self,
        x_0: torch.Tensor,
        policy_A,
        policy_B,
        horizon: int = 12,
        n_samples: int = 100
    ) -> Dict:
        """
        Compare outcomes under two treatment policies

        Args:
            x_0: Initial patient state
            policy_A: First treatment policy
            policy_B: Second treatment policy
            horizon: Prediction horizon
            n_samples: Number of samples per policy

        Returns:
            Dictionary with treatment effect estimates
        """
        twin_A = self.generate_digital_twin(x_0, policy_A, horizon, n_samples)
        twin_B = self.generate_digital_twin(x_0, policy_B, horizon, n_samples)

        treatment_effect = twin_A['mean_trajectory'] - twin_B['mean_trajectory']

        return {
            'trajectory_A': twin_A,
            'trajectory_B': twin_B,
            'treatment_effect': treatment_effect,
            'effect_uncertainty': np.sqrt(
                (twin_A['uncertainty']**2 + twin_B['uncertainty']**2).cpu().numpy()
            ) if twin_A['uncertainty'] is not None else None
        }

    def save(self, path: str):
        """Save trained model to disk"""
        checkpoint = {
            'config': self.config,
            'dag': self.dag,
            'scm_state': self.scm.state_dict() if self.scm else None,
            'encoder_state': self.confounder_encoder.state_dict() if self.confounder_encoder else None,
        }
        torch.save(checkpoint, path)
        print(f"✓ Model saved to {path}")

    def load(self, path: str):
        """Load trained model from disk"""
        checkpoint = torch.load(path)
        self.config = checkpoint['config']
        self.dag = checkpoint['dag']
        # TODO: Restore model states
        print(f"✓ Model loaded from {path}")
