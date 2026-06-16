"""
Stage 3: Structural Causal Model
Learn generative functions for causal simulation
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
import networkx as nx


class StructuralCausalModel(nn.Module):
    """
    Structural Causal Model: Learn to generate patient trajectories under interventions

    Models:
    - f_x: X_{t+1} = f_x(X_t, A_t, Z_t) + noise
    - f_y: Y_{t+1} = f_y(X_t, A_t, Z_t) + noise
    - f_z: Z_{t+1} = f_z(Z_t) + noise
    """

    def __init__(
        self,
        dim_x: int,
        dim_a: int,
        dim_z: int,
        dim_y: int,
        hidden_dim: int = 64,
        dag: nx.DiGraph = None
    ):
        """
        Args:
            dim_x: Dimension of patient covariates
            dim_a: Dimension of treatment/action
            dim_z: Dimension of latent confounders
            dim_y: Dimension of outcomes
            hidden_dim: Hidden layer dimension
            dag: Causal DAG structure
        """
        super().__init__()
        self.dim_x = dim_x
        self.dim_a = dim_a
        self.dim_z = dim_z
        self.dim_y = dim_y
        self.hidden_dim = hidden_dim
        self.dag = dag

        input_dim = dim_x + dim_a + dim_z

        # Generator for X_{t+1}
        self.f_x_mu = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim_x)
        )

        self.f_x_sigma = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim_x),
            nn.Softplus()  # σ > 0
        )

        # Generator for Y_{t+1}
        self.f_y_mu = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim_y)
        )

        self.f_y_sigma = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim_y),
            nn.Softplus()
        )

        # Generator for Z_{t+1} (latent confounder evolution)
        self.f_z = nn.Linear(dim_z, dim_z)

    def forward(
        self,
        x_t: torch.Tensor,
        a_t: torch.Tensor,
        z_t: torch.Tensor
    ) -> tuple:
        """
        Forward pass: Generate next state

        Args:
            x_t: (batch_size, dim_x)
            a_t: (batch_size, dim_a)
            z_t: (batch_size, dim_z)

        Returns:
            (x_next, y_next, z_next, x_mu, y_mu, x_sigma, y_sigma)
        """
        # Concatenate inputs
        h = torch.cat([x_t, a_t, z_t], dim=-1)

        # Generate X_{t+1}
        x_mu = self.f_x_mu(h)
        x_sigma = self.f_x_sigma(h)
        x_next = x_mu + x_sigma * torch.randn_like(x_mu)

        # Generate Y_{t+1}
        y_mu = self.f_y_mu(h)
        y_sigma = self.f_y_sigma(h)
        y_next = y_mu + y_sigma * torch.randn_like(y_mu)

        # Evolve Z_{t+1}
        z_next = self.f_z(z_t) + 0.1 * torch.randn_like(z_t)

        return x_next, y_next, z_next, x_mu, y_mu, x_sigma, y_sigma

    def reconstruction_loss(
        self,
        x_true: torch.Tensor,
        y_true: torch.Tensor,
        x_mu: torch.Tensor,
        y_mu: torch.Tensor,
        x_sigma: torch.Tensor,
        y_sigma: torch.Tensor
    ) -> torch.Tensor:
        """
        Gaussian negative log-likelihood

        NLL = -log p(x|μ,σ) = 0.5*(x-μ)²/σ² + 0.5*log(σ²)
        """
        # X reconstruction
        nll_x = 0.5 * torch.mean(
            ((x_true - x_mu) / x_sigma)**2 + torch.log(x_sigma**2)
        )

        # Y reconstruction
        nll_y = 0.5 * torch.mean(
            ((y_true - y_mu) / y_sigma)**2 + torch.log(y_sigma**2)
        )

        return nll_x + nll_y

    def causal_consistency_loss(self) -> torch.Tensor:
        """
        Regularization loss to enforce causal structure

        Non-parents should not influence a variable
        (simplification: not implemented yet)
        """
        return torch.tensor(0.0)

    def fit(
        self,
        data: torch.Tensor,
        z_posterior: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32,
        lr: float = 1e-3,
        device: str = 'cpu'
    ) -> list:
        """
        Train SCM on temporal transitions

        Args:
            data: (n_samples, n_timesteps, n_features)
            z_posterior: (n_samples * n_timesteps, dim_z) latent confounders
            epochs: Number of training epochs
            batch_size: Batch size
            lr: Learning rate
            device: 'cpu' or 'cuda'

        Returns:
            List of losses per epoch
        """
        self = self.to(device)

        # Convert to tensors
        if isinstance(data, np.ndarray):
            data = torch.from_numpy(data).float()
        z_posterior = torch.from_numpy(z_posterior).float() if isinstance(z_posterior, np.ndarray) else z_posterior

        data = data.to(device)
        z_posterior = z_posterior.to(device)

        # Extract temporal transitions
        # For each sample: (X_t, A_t, Z_t) → (X_{t+1}, Y_{t+1}, Z_{t+1})
        n_samples, n_timesteps, n_features = data.shape

        # Extract features by position (assumes layout: X...X A Y [U])
        # Last features are A, Y, and possibly latent U
        # A is at position (-3), Y is at position (-2), U is at position (-1)
        x_data = data[..., :self.dim_x]  # First dim_x features are X
        a_data = data[..., -3:-2]  # Second to last is A
        y_data = data[..., -2:-1]  # Last two is Y (keep dimension)

        # Create pairs (t, t+1)
        x_t_list = []
        a_t_list = []
        z_t_list = []
        x_next_list = []
        y_next_list = []

        idx = 0
        for sample in range(n_samples):
            for t in range(n_timesteps - 1):
                x_t_list.append(x_data[sample, t])
                a_t_list.append(a_data[sample, t])
                z_t_list.append(z_posterior[idx])
                x_next_list.append(x_data[sample, t+1])
                y_next_list.append(y_data[sample, t+1])
                idx += 1

        # Stack into batches
        x_t = torch.stack(x_t_list)
        a_t = torch.stack(a_t_list)
        z_t = torch.stack(z_t_list)
        x_next = torch.stack(x_next_list)
        y_next = torch.stack(y_next_list)

        dataset = TensorDataset(x_t, a_t, z_t, x_next, y_next)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # Optimizer
        optimizer = optim.Adam(self.parameters(), lr=lr)

        # Training
        print(f"Training SCM for {epochs} epochs...")
        losses = []

        for epoch in range(epochs):
            epoch_loss = 0

            for batch_x_t, batch_a_t, batch_z_t, batch_x_next, batch_y_next in loader:
                # Forward
                x_pred, y_pred, z_pred, x_mu, y_mu, x_sigma, y_sigma = \
                    self(batch_x_t, batch_a_t, batch_z_t)

                # Loss
                recon_loss = self.reconstruction_loss(
                    batch_x_next, batch_y_next,
                    x_mu, y_mu, x_sigma, y_sigma
                )
                causal_loss = self.causal_consistency_loss()
                loss = recon_loss + 0.1 * causal_loss

                # Backward
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            epoch_loss /= len(loader)
            losses.append(epoch_loss)

            if (epoch + 1) % max(1, epochs // 10) == 0:
                print(f"  Epoch {epoch+1}/{epochs}: Loss = {epoch_loss:.4f}")

        print(f"✓ SCM training complete. Final loss: {losses[-1]:.4f}")
        return losses
