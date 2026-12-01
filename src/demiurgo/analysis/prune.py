"""Keep only the latent directions that the learned manifold uses.

Every method gives an ordered basis: a (d, d) matrix whose first m columns are
the m directions kept when the embedding is pruned to size m.
"""

import torch
from torch import nn

from demiurgo.analysis.loading import ModelPair


def sorted_eigen(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Eigenvalues (largest first) and eigenvectors of a symmetric matrix."""
    values, vectors = torch.linalg.eigh(matrix.double())
    order = values.argsort(descending=True)
    return values[order].clamp_min(0), vectors[:, order]


def tangent_directions(gram, count) -> tuple[torch.Tensor, torch.Tensor]:
    """Directions the decoder uses along the walks, from the average V S^2 V^T."""
    return sorted_eigen(torch.as_tensor(gram) / float(count))


def pca_directions(reference: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Directions in which the real embeddings spread out."""
    centered = reference.double() - reference.double().mean(dim=0)
    return sorted_eigen(centered.T @ centered / (len(reference) - 1))


def energy_count(values: torch.Tensor, fraction: float) -> int:
    """Number of leading values that hold ``fraction`` of their sum."""
    cumulative = values.cumsum(dim=0) / values.sum()
    return min(int((cumulative < fraction).sum()) + 1, len(values))


def ordered_bases(gram, count, reference: torch.Tensor, seed: int = 0) -> dict:
    """The five ways of choosing directions compared by the pruning script.

    walk: tangent directions found by the manifold walk.
    pca: directions of largest variance of the real embeddings.
    channels_walk: single channels, by their weight in the tangent directions.
    channels_variance: single channels, by their variance on real images.
    random: random directions, as a control.
    """
    latent_dim = reference.shape[1]
    gram = torch.as_tensor(gram, dtype=torch.float64)
    identity = torch.eye(latent_dim, dtype=torch.float64)
    channel_use = gram.diagonal()
    channel_variance = reference.double().var(dim=0)
    generator = torch.Generator().manual_seed(seed)
    gaussian = torch.randn(latent_dim, latent_dim, generator=generator, dtype=torch.float64)

    bases = {
        "walk": tangent_directions(gram, count)[1],
        "pca": pca_directions(reference)[1],
        "channels_walk": identity[:, channel_use.argsort(descending=True)],
        "channels_variance": identity[:, channel_variance.argsort(descending=True)],
        "random": torch.linalg.qr(gaussian)[0],
    }
    return {name: basis.float() for name, basis in bases.items()}


def project(z: torch.Tensor, mean: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Remove from z everything outside the directions in ``basis`` (d, m)."""
    return mean + (z - mean) @ basis @ basis.T


class ReducedEncoder(nn.Module):
    """Encoder whose output is the m coordinates along the kept directions."""

    def __init__(self, encoder, mean: torch.Tensor, basis: torch.Tensor) -> None:
        super().__init__()
        self.encoder = encoder
        self.register_buffer("mean", mean)
        self.register_buffer("basis", basis)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return (self.encoder(images) - self.mean) @ self.basis


class LiftedDecoder(nn.Module):
    """Decoder that takes the m coordinates and rebuilds a full embedding."""

    def __init__(self, decoder, mean: torch.Tensor, basis: torch.Tensor) -> None:
        super().__init__()
        self.decoder = decoder
        self.register_buffer("mean", mean)
        self.register_buffer("basis", basis)

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.mean + coordinates @ self.basis.T)


def pruned_pair(pair: ModelPair, mean: torch.Tensor, basis: torch.Tensor) -> ModelPair:
    """The same models, seen through a latent space of size m.

    The walk works on it unchanged: it walks, measures Jacobians and compares
    activations in the m kept coordinates.
    """
    mean, basis = mean.to(pair.device), basis.to(pair.device)
    return ModelPair(
        encoder=ReducedEncoder(pair.encoder, mean, basis),
        decoder=LiftedDecoder(pair.decoder, mean, basis),
        mean=pair.mean,
        std=pair.std,
        regime=pair.regime,
        split_path=pair.split_path,
        checkpoints=pair.checkpoints,
    )
