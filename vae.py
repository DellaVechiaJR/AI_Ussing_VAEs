"""Implementação de um VAE convolucional para MNIST."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Blocos básicos
# ---------------------------------------------------------------------------


class Encoder(nn.Module):
    """Encoder convolucional que gera média e log-variância."""

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        self.fc_mu = nn.Linear(64 * 7 * 7, latent_dim)
        self.fc_logvar = nn.Linear(64 * 7 * 7, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.features(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar


class Decoder(nn.Module):
    """Decoder que reconstrói imagens de 28x28 a partir de ``z``."""

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 64 * 7 * 7),
            nn.ReLU(inplace=True),
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z)
        h = h.view(-1, 64, 7, 7)
        logits = self.deconv(h)
        # Usamos Sigmoid para garantir valores em [0, 1]
        return torch.sigmoid(logits)


# ---------------------------------------------------------------------------
# Modelo completo
# ---------------------------------------------------------------------------


class VAE(nn.Module):
    """Variational Autoencoder com encoder/decoder convolucionais."""

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)

    def reparameterizar(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Amostra ``z`` usando o truque da reparametrização."""

        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encoder(x)
        z = self.reparameterizar(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar

    @torch.no_grad()
    def gerar_amostras(self, n: int = 64, device: torch.device | None = None) -> torch.Tensor:
        """Gera ``n`` amostras novas a partir de ``N(0, I)``."""

        if device is None:
            device = next(self.parameters()).device
        z = torch.randn(n, self.encoder.fc_mu.out_features, device=device)
        samples = self.decoder(z)
        return samples.cpu()

    @torch.no_grad()
    def reconstruir(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstrói um batch de imagens ``x``."""

        recon, _, _ = self.forward(x)
        return recon

    @torch.no_grad()
    def interpolar(self, x1: torch.Tensor, x2: torch.Tensor, passos: int = 10) -> torch.Tensor:
        """Interpola linearmente entre ``x1`` e ``x2`` no espaço latente."""

        mu1, logvar1 = self.encoder(x1)
        mu2, logvar2 = self.encoder(x2)
        z1 = self.reparameterizar(mu1, logvar1)
        z2 = self.reparameterizar(mu2, logvar2)

        interpolacoes = []
        for t in torch.linspace(0, 1, passos, device=x1.device):
            zt = (1 - t) * z1 + t * z2
            interpolacoes.append(self.decoder(zt))
        return torch.cat(interpolacoes, dim=0)


# ---------------------------------------------------------------------------
# Função de perda
# ---------------------------------------------------------------------------


def loss_vae(reconstrucoes: torch.Tensor, entradas: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Calcula as perdas de reconstrução e KL.

    Returns:
        total: perda total sem o fator ``beta`` (para ser usado externamente).
        rec_loss: perda média de reconstrução.
        kl_loss: perda média KL.
    """

    rec_loss = F.binary_cross_entropy(reconstrucoes, entradas, reduction="mean")
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    total = rec_loss + kl_loss
    return total, rec_loss, kl_loss


__all__ = [
    "Encoder",
    "Decoder",
    "VAE",
    "loss_vae",
]