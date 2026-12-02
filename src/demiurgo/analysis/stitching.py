"""Closed-form maps between the activations of two networks, for model stitching.

Activations are given as rows (samples) by columns (channels). For a conv layer
each spatial position of each image is a sample, so a map is a 1x1 convolution.

Maps, all fitted on activations of the same images in both networks:

- ``procrustes``: rotation plus one global scale, as in Plato's Key.
  ``z_b = mu_b + s R (z_a - mu_a)``.
- ``whitened``: rotation between the whitened spaces, then B's covariance.
  ``z_b = mu_b + C_b^(1/2) R C_a^(-1/2) (z_a - mu_a)``. Each direction weighs by
  its correlation with the other network, not by its variance.
- ``affine``: least squares with a small ridge. The best linear map in MSE.
- ``random``: a random rotation with the Procrustes scale (control).

The control with mismatched images (Procrustes on shuffled pairs) is built by
the caller, who knows which rows belong to which image.
"""

from dataclasses import dataclass

import torch

MAPS = ("procrustes", "whitened", "affine", "random")


@dataclass
class LinearMap:
    W: torch.Tensor  # (d_b, d_a)
    mean_a: torch.Tensor  # (d_a,)
    mean_b: torch.Tensor  # (d_b,)

    def __call__(self, z_a: torch.Tensor) -> torch.Tensor:
        W, mean_a, mean_b = (t.to(z_a) for t in (self.W, self.mean_a, self.mean_b))
        return (z_a - mean_a) @ W.T + mean_b


def _orthogonal(b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """R minimising ||b - a R^T||, semi-orthogonal if the widths differ."""
    U, _, Vt = torch.linalg.svd(b.T @ a, full_matrices=False)
    return U @ Vt


def _sym_power(cov: torch.Tensor, power: float, eps: float) -> torch.Tensor:
    values, vectors = torch.linalg.eigh(cov)
    values = values.clamp_min(0) + eps * values.clamp_min(0).mean()
    return (vectors * values**power) @ vectors.T


def random_orthogonal(d_b: int, d_a: int, generator: torch.Generator) -> torch.Tensor:
    q, r = torch.linalg.qr(
        torch.randn(max(d_a, d_b), max(d_a, d_b), generator=generator, dtype=torch.float64)
    )
    q = q * torch.sign(torch.diagonal(r))
    return q[:d_b, :d_a]


def fit_map(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    kind: str,
    *,
    eps: float = 1e-3,
    ridge: float = 1e-3,
    seed: int = 0,
) -> LinearMap:
    """Fit a map from A's activations to B's on paired rows."""
    if kind not in MAPS:
        raise ValueError(f"kind must be one of {MAPS}, got {kind!r}")
    if z_a.shape[0] != z_b.shape[0]:
        raise ValueError("A and B need the same number of rows")
    z_a, z_b = z_a.double(), z_b.double()
    generator = torch.Generator().manual_seed(seed)

    mean_a, mean_b = z_a.mean(0), z_b.mean(0)
    a, b = z_a - mean_a, z_b - mean_b
    d_a, d_b = a.shape[1], b.shape[1]
    scale = b.norm() / a.norm().clamp_min(1e-12)

    if kind == "procrustes":
        W = scale * _orthogonal(b, a)
    elif kind == "random":
        W = scale * random_orthogonal(d_b, d_a, generator)
    elif kind == "whitened":
        n = a.shape[0]
        cov_a, cov_b = a.T @ a / n, b.T @ b / n
        inv_sqrt_a = _sym_power(cov_a, -0.5, eps)
        sqrt_b = _sym_power(cov_b, 0.5, eps)
        R = _orthogonal(b @ _sym_power(cov_b, -0.5, eps), a @ inv_sqrt_a)
        W = sqrt_b @ R @ inv_sqrt_a
    else:  # affine
        gram = a.T @ a
        gram = gram + ridge * gram.trace() / d_a * torch.eye(d_a, dtype=gram.dtype)
        W = torch.linalg.solve(gram, a.T @ b).T
    return LinearMap(W=W, mean_a=mean_a, mean_b=mean_b)


def to_rows(h: torch.Tensor) -> torch.Tensor:
    """(N, C, H, W) or (N, C) -> (samples, C), image-major."""
    if h.ndim == 4:
        return h.permute(0, 2, 3, 1).reshape(-1, h.shape[1])
    return h


def from_rows(rows: torch.Tensor, like_shape: tuple[int, ...]) -> torch.Tensor:
    """Inverse of :func:`to_rows` for a tensor of shape ``like_shape``."""
    if len(like_shape) == 4:
        n, _, height, width = like_shape
        return rows.reshape(n, height, width, -1).permute(0, 3, 1, 2).contiguous()
    return rows


def apply_map(m: LinearMap, h_a: torch.Tensor, shape_b: tuple[int, ...]) -> torch.Tensor:
    """Map A's activations to the shape of B's (same spatial grid)."""
    rows = m(to_rows(h_a).double()).float()
    out_shape = (h_a.shape[0], *shape_b[1:])
    return from_rows(rows, out_shape)
