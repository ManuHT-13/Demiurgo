"""Convolutional autoencoder for 64x64 RGB images."""

import torch
import torch.nn as nn


class ConvAutoencoder64(nn.Module):
    """Four-stage convolutional encoder with a 64-dimensional bottleneck."""

    def __init__(self, latent_dim: int = 64) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder_convs = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
        )
        self.to_latent = nn.Linear(256 * 4 * 4, latent_dim)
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

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1:] != (3, 64, 64):
            raise ValueError(
                f"Expected images with shape (B, 3, 64, 64), got {tuple(images.shape)}"
            )
        features = self.encoder_convs(images)
        return self.to_latent(features.flatten(start_dim=1))

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        if latents.ndim != 2 or latents.shape[1] != self.latent_dim:
            raise ValueError(
                f"Expected latents with shape (B, {self.latent_dim}), "
                f"got {tuple(latents.shape)}"
            )
        features = self.from_latent(latents).reshape(-1, 256, 4, 4)
        return self.decoder_convs(features)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(images))