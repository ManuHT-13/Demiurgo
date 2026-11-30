"""Convolutional decoder for 64x64 RGB images.

Mirrors the decoder half of ``ConvAutoencoder64``. Layer names match, so the
weights of a trained autoencoder can be loaded directly into this module.
"""

import torch
import torch.nn as nn


class ConvDecoder64(nn.Module):
    """Four-stage transposed-convolution decoder from a latent vector."""

    def __init__(self, latent_dim: int = 64) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.from_latent = nn.Linear(latent_dim, 256 * 4 * 4)
        self.decoder_convs = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        if latents.ndim != 2 or latents.shape[1] != self.latent_dim:
            raise ValueError(
                f"Expected latents with shape (B, {self.latent_dim}), "
                f"got {tuple(latents.shape)}"
            )
        features = self.from_latent(latents).reshape(-1, 256, 4, 4)
        return self.decoder_convs(features)
