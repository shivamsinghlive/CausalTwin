"""
Stage 2: Latent Confounder Inference
Use VAE to infer unobserved confounders from observed data
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
import networkx as nx


class ConfoundingEncoder(nn.Module):
    """
    Variational Autoencoder for inferring latent confounders

    Models:
    - Encoder: q(Z|X,A,Y) → posterior over latent confounders
    - Decoders: p(X|Z), p(A|Z,X), p(Y|Z,A,X) → generative model
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 5,
        hidden_dim: int = 64,
        dag: nx.DiGraph = None
    ):
        """
        Args:
            input_dim: Total dimension of observed variables (X, A, Y)
            latent_dim: Dimension of latent confounder space
            hidden_dim: Hidden layer dimension
            dag: Causal DAG for structural constraints
        """
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.dag = dag

        # Encoder: q(Z | X, A, Y)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim * 2)  # μ and log(σ²)
        )

        # Decoder for X: p(X | Z)
        self.decoder_x = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)  # simplified: reconstruct all
        )

        # Prior: standard normal
        self.register_buffer('prior_mu', torch.zeros(latent_dim))
        self.register_buffer('prior_logvar', torch.zeros(latent_dim))

    def encode(self, x: torch.Tensor) -> torch.distributions.Normal:
        """
        Encode to latent space

        Args:
            x: (batch_size, input_dim)

        Returns:
            Gaussian distribution over Z
        """
        h = self.encoder(x)
        mu, logvar = h.chunk(2, dim=-1)
        std = torch.exp(0.5 * logvar)
        return torch.distributions.Normal(mu, std)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode from latent space

        Args:
            z: (batch_size, latent_dim)

        Returns:
            (batch_size, input_dim)
        """
        return self.decoder_x(z)

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Forward pass: encode then decode

        Returns:
            (x_recon, z_sample, mu, logvar)
        """
        h = self.encoder(x)
        mu, logvar = h.chunk(2, dim=-1)

        # Reparameterization trick
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std

        # Decode
        x_recon = self.decode(z)

        return x_recon, z, mu, logvar

    def elbo_loss(
        self,
        x: torch.Tensor,
        x_recon: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        beta: float = 1.0
    ) -> torch.Tensor:
        """
        Evidence Lower Bound (ELBO) loss

        ELBO = E_q[log p(x|z)] - β * KL(q(z|x) || p(z))

        Args:
            x: Original data
            x_recon: Reconstructed data
            mu, logvar: Latent distribution parameters
            beta: KL weighting (0 < beta <= 1)

        Returns:
            Scalar loss
        """
        # Reconstruction loss (Gaussian likelihood)
        recon_loss = torch.mean(torch.sum((x - x_recon)**2, dim=1))

        # KL divergence: N(μ, σ²) vs N(0, 1)
        kl_loss = -0.5 * torch.mean(
            torch.sum(1 + logvar - mu**2 - torch.exp(logvar), dim=1)
        )

        return recon_loss + beta * kl_loss

    def fit(
        self,
        data: torch.Tensor,
        epochs: int = 100,
        batch_size: int = 32,
        lr: float = 1e-3,
        beta: float = 1.0,
        device: str = 'cpu'
    ) -> np.ndarray:
        """
        Train VAE on observational data

        Args:
            data: (n_samples, n_timesteps, n_features) or (n_samples, n_features)
            epochs: Number of training epochs
            batch_size: Batch size
            lr: Learning rate
            beta: KL weight
            device: 'cpu' or 'cuda'

        Returns:
            Posterior samples of Z for all data
        """
        # Move to device
        self = self.to(device)
        data = data.to(device) if isinstance(data, torch.Tensor) else torch.from_numpy(data).float().to(device)

        # Flatten time dimension if present
        if data.dim() == 3:
            n_samples, n_timesteps, n_features = data.shape
            data = data.reshape(n_samples * n_timesteps, n_features)

        # Create data loader
        dataset = TensorDataset(data)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # Optimizer
        optimizer = optim.Adam(self.parameters(), lr=lr)

        # Training loop
        print(f"Training VAE for {epochs} epochs...")
        losses = []

        for epoch in range(epochs):
            epoch_loss = 0
            for batch, in loader:
                # Forward
                x_recon, z, mu, logvar = self(batch)

                # Loss
                loss = self.elbo_loss(batch, x_recon, mu, logvar, beta=beta)

                # Backward
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            epoch_loss /= len(loader)
            losses.append(epoch_loss)

            if (epoch + 1) % max(1, epochs // 10) == 0:
                print(f"  Epoch {epoch+1}/{epochs}: Loss = {epoch_loss:.4f}")

        print(f"✓ VAE training complete. Final loss: {losses[-1]:.4f}")

        # Encode all data to get Z posterior
        self.eval()
        with torch.no_grad():
            z_samples = []
            for batch, in loader:
                _, z, _, _ = self(batch)
                z_samples.append(z.cpu().numpy())
            z_posterior = np.vstack(z_samples)

        return z_posterior
