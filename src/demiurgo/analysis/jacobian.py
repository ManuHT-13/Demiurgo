"""Matrix-free Jacobian of a decoder.

``decode`` maps latents (B, d) to images (B, ...). The output of each sample
must depend only on its own latent (no batch statistics), so a whole batch of
Jacobians can be probed in one pass. Images are flattened to size D.
"""

from typing import Callable, NamedTuple

import torch
from torch.func import jvp, vjp, vmap


Decode = Callable[[torch.Tensor], torch.Tensor]


class SVDResult(NamedTuple):
    U: torch.Tensor  # (B, D, k), tangent directions in image space
    S: torch.Tensor  # (B, k)
    V: torch.Tensor  # (B, d, k), tangent directions in latent space
    residual: torch.Tensor  # (B, k), ||J v - s u|| / s1. Near 0 if converged


def jacobian_product(
    decode: Decode, z: torch.Tensor, V: torch.Tensor, chunk_size: int = 32
) -> torch.Tensor:
    """J V for latent directions V (B, d, p). Returns (B, D, p)."""

    def push_forward(tangent):
        return jvp(decode, (z,), (tangent,))[1].flatten(start_dim=1)

    columns = vmap(push_forward, chunk_size=chunk_size)(V.permute(2, 0, 1))
    return columns.permute(1, 2, 0)


def _transposed_product(
    decode: Decode, z: torch.Tensor, U: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    """J^T U for image directions U (B, D, p). Returns (B, d, p)."""
    output, pull_back = vjp(decode, z)

    def pull(cotangent):
        return pull_back(cotangent.reshape(output.shape))[0]

    rows = vmap(pull, chunk_size=chunk_size)(U.permute(2, 0, 1))
    return rows.permute(1, 2, 0)


def _random_directions(
    z: torch.Tensor, count: int, seed: int
) -> torch.Tensor:
    """The same Gaussian directions for every point, so batching has no effect."""
    generator = torch.Generator().manual_seed(seed)
    directions = torch.randn(z.shape[1], count, generator=generator)
    return directions.to(z).expand(z.shape[0], -1, -1)


def top_svd(
    decode: Decode,
    z: torch.Tensor,
    k: int,
    oversample: int = 10,
    n_iter: int = 4,
    seed: int = 0,
    chunk_size: int = 32,
) -> SVDResult:
    """Top-k singular triplets of J(z) with a randomized SVD."""
    latent_dim = z.shape[1]
    if not 1 <= k <= latent_dim:
        raise ValueError(f"k must be in [1, {latent_dim}]")
    width = min(latent_dim, k + oversample)

    start = _random_directions(z, width, seed)
    Q = torch.linalg.qr(jacobian_product(decode, z, start, chunk_size))[0]
    for _ in range(n_iter):
        right = torch.linalg.qr(_transposed_product(decode, z, Q, chunk_size))[0]
        Q = torch.linalg.qr(jacobian_product(decode, z, right, chunk_size))[0]

    # J is approximated by Q Q^T J, and J^T Q is small enough to decompose.
    projected = _transposed_product(decode, z, Q, chunk_size)
    V, S, rotation = torch.linalg.svd(projected, full_matrices=False)
    U = Q @ rotation.transpose(1, 2)
    U, S, V = U[..., :k], S[:, :k], V[..., :k]

    # Fix the sign: the largest component of each v is positive.
    largest = V.gather(1, V.abs().argmax(dim=1, keepdim=True))
    U, V = U * largest.sign(), V * largest.sign()

    error = jacobian_product(decode, z, V, chunk_size) - U * S[:, None, :]
    residual = error.norm(dim=1) / S[:, :1].clamp_min(1e-12)
    return SVDResult(U, S, V, residual)


def frobenius_norm(
    decode: Decode,
    z: torch.Tensor,
    n_probes: int = 32,
    seed: int = 1,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Hutchinson estimate of ||J||_F, using E||J g||^2 with Gaussian g."""
    probes = _random_directions(z, n_probes, seed)
    products = jacobian_product(decode, z, probes, chunk_size)
    return products.square().sum(dim=1).mean(dim=1).sqrt()
