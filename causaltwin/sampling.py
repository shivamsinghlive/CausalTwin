"""
Stage 4: Interventional Trajectory Sampling
Generate counterfactual patient trajectories under treatment policies
"""

import torch
import numpy as np
from typing import Callable, Tuple, Optional
import networkx as nx


class TrajectorySampler:
    """
    Sample complete patient trajectories under counterfactual treatment policies
    """

    def __init__(
        self,
        scm,  # StructuralCausalModel
        encoder,  # ConfoundingEncoder
        dag: nx.DiGraph = None
    ):
        """
        Args:
            scm: Trained StructuralCausalModel
            encoder: Trained ConfoundingEncoder for Z inference
            dag: Causal DAG (optional, for structural guidance)
        """
        self.scm = scm
        self.encoder = encoder
        self.dag = dag

    def sample(
        self,
        x_0: torch.Tensor,
        policy: Callable,
        horizon: int = 12,
        n_samples: int = 100,
        device: str = 'cpu'
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample counterfactual trajectories under policy

        Args:
            x_0: Initial patient state (dim_x,)
            policy: π(x_t, z_t, history) → a_t (action at time t)
            horizon: Number of timesteps to simulate
            n_samples: Number of parallel trajectory samples
            device: 'cpu' or 'cuda'

        Returns:
            (trajectories, uncertainties)
            trajectories: (n_samples, horizon, dim_x + dim_y)
            uncertainties: (n_samples, horizon, dim_x + dim_y)
        """
        self.scm = self.scm.to(device)
        self.encoder = self.encoder.to(device)

        # Ensure x_0 is batch
        if x_0.dim() == 1:
            x_0 = x_0.unsqueeze(0)

        # Extract just the X features (first dim_x dimensions)
        # Assuming x_0 contains [X features | A | Y | ...]
        x_0_x_only = x_0[:, :self.scm.dim_x].clone()

        # Expand to multiple samples
        x_0_x = x_0_x_only.repeat(n_samples, 1).to(device)
        x_0 = x_0.repeat(n_samples, 1).to(device)

        # Infer initial latent state
        # For simplicity: encode using first timestep
        self.encoder.eval()
        with torch.no_grad():
            # Pad x_0 if needed to match encoder's expected input size
            if x_0.shape[-1] < self.encoder.input_dim:
                # Pad with zeros to match training dimensionality
                padding = torch.zeros(n_samples, self.encoder.input_dim - x_0.shape[-1]).to(device)
                x_0_padded = torch.cat([x_0, padding], dim=-1)
            else:
                x_0_padded = x_0

            z_dist = self.encoder.encode(x_0_padded)
            z_0 = z_dist.sample()

        self.scm.eval()

        # Storage for trajectories
        trajectories_x = []
        trajectories_y = []
        uncertainties_x = []
        uncertainties_y = []

        # Tracking
        x_t = x_0_x  # Use only X features
        z_t = z_0
        history_x = [x_t.clone()]
        history_y = []

        epistemic_var_x = 0.01 * torch.ones_like(x_t)
        epistemic_var_y = 0.01 * torch.ones(n_samples, 1).to(device)

        # Ancestral sampling
        with torch.no_grad():
            for step in range(horizon):
                # Get action from policy
                # (simplified: assume policy returns scalar or small tensor)
                if callable(policy):
                    # Call policy for each sample
                    a_t_list = []
                    for i in range(n_samples):
                        a_i = policy(x_t[i:i+1], z_t[i:i+1], history=[history_x, history_y])
                        if isinstance(a_i, (int, float, np.number)):
                            a_i = torch.tensor([[a_i]], device=device)
                        elif isinstance(a_i, torch.Tensor) and a_i.dim() == 0:
                            a_i = a_i.unsqueeze(0).unsqueeze(0)
                        a_t_list.append(a_i)
                    a_t = torch.cat(a_t_list, dim=0)
                else:
                    # Assume policy is a constant
                    a_t = torch.full((n_samples, 1), policy, device=device)

                # SCM forward pass
                x_next, y_next, z_next, x_mu, y_mu, x_sigma, y_sigma = \
                    self.scm(x_t, a_t, z_t)

                # Update uncertainties
                aleatoric_var_x = x_sigma**2
                aleatoric_var_y = y_sigma**2

                epistemic_var_x = 0.9 * epistemic_var_x + 0.1 * aleatoric_var_x
                epistemic_var_y = 0.9 * epistemic_var_y + 0.1 * aleatoric_var_y

                total_var_x = aleatoric_var_x + epistemic_var_x
                total_var_y = aleatoric_var_y + epistemic_var_y

                # Store
                trajectories_x.append(x_next.detach().cpu())
                trajectories_y.append(y_next.detach().cpu())
                uncertainties_x.append(total_var_x.detach().cpu())
                uncertainties_y.append(total_var_y.detach().cpu())

                # Update for next step
                x_t = x_next
                z_t = z_next
                history_x.append(x_t.clone())
                history_y.append(y_next.clone())

        # Stack trajectories
        traj_x = torch.stack(trajectories_x, dim=1)  # (n_samples, horizon, dim_x)
        traj_y = torch.stack(trajectories_y, dim=1)  # (n_samples, horizon, 1)
        trajectories = torch.cat([traj_x, traj_y], dim=-1)  # (n_samples, horizon, dim_x+1)

        uncert_x = torch.stack(uncertainties_x, dim=1)  # (n_samples, horizon, dim_x)
        uncert_y = torch.stack(uncertainties_y, dim=1)  # (n_samples, horizon, 1)
        uncertainties = torch.cat([uncert_x, uncert_y], dim=-1)

        return trajectories, uncertainties

    def estimate_individual_treatment_effect(
        self,
        x_0: torch.Tensor,
        policy_a1: Callable,
        policy_a0: Callable,
        horizon: int = 12,
        n_samples: int = 100,
        device: str = 'cpu'
    ) -> Tuple[float, float]:
        """
        Estimate Individual Treatment Effect (ITE)

        ITE = E[Y(do(A=1))] - E[Y(do(A=0))]

        Args:
            x_0: Initial patient state
            policy_a1: Treatment policy (give treatment)
            policy_a0: Control policy (don't give treatment)
            horizon: Prediction horizon
            n_samples: Number of MC samples
            device: Device

        Returns:
            (ite_mean, ite_std)
        """
        # Sample under treatment
        traj_a1, _ = self.sample(x_0, policy_a1, horizon, n_samples, device)
        y_a1 = traj_a1[:, -1, -1]  # Final outcome (last feature)

        # Sample under control
        traj_a0, _ = self.sample(x_0, policy_a0, horizon, n_samples, device)
        y_a0 = traj_a0[:, -1, -1]

        # ITE
        ite_samples = y_a1 - y_a0
        ite_mean = ite_samples.mean().item()
        ite_std = ite_samples.std().item()

        return ite_mean, ite_std

    def estimate_conditional_average_treatment_effect(
        self,
        x_0_batch: torch.Tensor,
        policy_a1: Callable,
        policy_a0: Callable,
        horizon: int = 12,
        n_samples: int = 100,
        device: str = 'cpu'
    ) -> Tuple[float, float]:
        """
        Estimate Conditional Average Treatment Effect (CATE)

        CATE(x) = E[Y(do(A=1)) | X=x] - E[Y(do(A=0)) | X=x]

        Args:
            x_0_batch: Batch of initial states (n_patients, dim_x)
            policy_a1: Treatment policy
            policy_a0: Control policy
            horizon: Prediction horizon
            n_samples: Samples per patient
            device: Device

        Returns:
            (cate_mean, cate_std)
        """
        cate_samples = []

        for i in range(x_0_batch.shape[0]):
            x_0_i = x_0_batch[i:i+1]
            ite_mean, ite_std = self.estimate_individual_treatment_effect(
                x_0_i, policy_a1, policy_a0, horizon, n_samples, device
            )
            cate_samples.append(ite_mean)

        cate_mean = np.mean(cate_samples)
        cate_std = np.std(cate_samples)

        return cate_mean, cate_std
