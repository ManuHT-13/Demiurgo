"""Alignment without pairs: whiten each network on its own, then find a rotation.

Whitening needs no pairs: each side's mean and covariance come from its own
images. What is left is a rotation between two isotropic clouds, which second
moments cannot fix (every rotation preserves an identity covariance). Only the
higher-order shape of the clouds (clusters, sparsity from the ReLUs) can.

- :func:`sinkhorn`: entropic optimal transport, log domain.
- :func:`wasserstein_procrustes`: alternate a transport plan and a Procrustes
  rotation, annealing the entropy (Grave et al., 2019 style).
- :func:`gromov_wasserstein`: correspondence from intra-cloud distances only,
  used as an initialisation that needs no common coordinates.
"""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from demiurgo.analysis.stitching import LinearMap, _orthogonal, _sym_power


@dataclass
class Whitener:
    mean: torch.Tensor
    inv_sqrt: torch.Tensor
    sqrt: torch.Tensor

    @classmethod
    def fit(cls, z: torch.Tensor, eps: float = 1e-3) -> "Whitener":
        z = z.double()
        mean = z.mean(0)
        cov = (z - mean).T @ (z - mean) / z.shape[0]
        return cls(mean, _sym_power(cov, -0.5, eps), _sym_power(cov, 0.5, eps))

    def __call__(self, z: torch.Tensor) -> torch.Tensor:
        return (z.double() - self.mean) @ self.inv_sqrt


def compose(white_a: Whitener, white_b: Whitener, R: torch.Tensor) -> LinearMap:
    """z_b = mu_b + C_b^(1/2) R C_a^(-1/2) (z_a - mu_a)."""
    return LinearMap(W=white_b.sqrt @ R @ white_a.inv_sqrt, mean_a=white_a.mean, mean_b=white_b.mean)


def sq_dists(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (x.pow(2).sum(1)[:, None] + y.pow(2).sum(1)[None, :] - 2 * x @ y.T).clamp_min(0)


def sinkhorn(cost: torch.Tensor, reg: float, iters: int = 200) -> torch.Tensor:
    """Plan with uniform marginals; ``reg`` is relative to the median cost."""
    n, m = cost.shape
    eps = reg * cost.median()
    log_k = -cost / eps
    f = torch.zeros(n, dtype=cost.dtype)
    g = torch.zeros(m, dtype=cost.dtype)
    log_a, log_b = -np.log(n), -np.log(m)
    for _ in range(iters):
        f = log_a - torch.logsumexp(log_k + g[None, :], dim=1)
        g = log_b - torch.logsumexp(log_k + f[:, None], dim=0)
    return torch.exp(log_k + f[:, None] + g[None, :])


def assignment_cost(x: torch.Tensor, y: torch.Tensor) -> tuple[float, np.ndarray]:
    """Exact matching (same number of points): mean squared distance and columns."""
    cost = sq_dists(x, y)
    rows, cols = linear_sum_assignment(cost.numpy())
    return float(cost[rows, cols].mean()), cols


def wasserstein_procrustes(
    x: torch.Tensor,
    y: torch.Tensor,
    R0: torch.Tensor,
    regs: tuple[float, ...] = (0.5, 0.2, 0.1, 0.05, 0.02, 0.01),
    inner: int = 5,
    exact_rounds: int = 5,
) -> tuple[torch.Tensor, float]:
    """Rotation R with x R^T close to y as distributions. Returns (R, final cost)."""
    R = R0.clone()
    for reg in regs:
        for _ in range(inner):
            plan = sinkhorn(sq_dists(x @ R.T, y), reg)
            target = (plan / plan.sum(1, keepdim=True)) @ y  # barycentric match
            R = _orthogonal(target, x)
    for _ in range(exact_rounds):
        _, cols = assignment_cost(x @ R.T, y)
        R = _orthogonal(y[cols], x)
    cost, _ = assignment_cost(x @ R.T, y)
    return R, cost


def gromov_wasserstein(
    x: torch.Tensor, y: torch.Tensor, reg: float = 0.05, outer: int = 30
) -> torch.Tensor:
    """Entropic GW plan between two clouds with the square loss (Peyré et al., 2016)."""
    cx, cy = sq_dists(x, x).sqrt(), sq_dists(y, y).sqrt()
    cx, cy = cx / cx.mean(), cy / cy.mean()
    n, m = cx.shape[0], cy.shape[0]
    p = torch.full((n,), 1 / n, dtype=x.dtype)
    q = torch.full((m,), 1 / m, dtype=x.dtype)
    const = (cx**2 @ p)[:, None] + (cy**2 @ q)[None, :]
    plan = p[:, None] * q[None, :]
    for _ in range(outer):
        grad = const - 2 * cx @ plan @ cy.T
        plan = sinkhorn(grad - grad.min(), reg)
    return plan


def rotation_from_plan(x: torch.Tensor, y: torch.Tensor, plan: torch.Tensor) -> torch.Tensor:
    target = (plan / plan.sum(1, keepdim=True)) @ y
    return _orthogonal(target, x)
