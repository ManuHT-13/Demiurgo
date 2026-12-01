"""Local dimension from the Jacobian spectrum, and the TwoNN estimator."""

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors


def local_dimension(
    S: torch.Tensor, rel_threshold: float = 0.05
) -> tuple[torch.Tensor, torch.Tensor]:
    """Count singular values above ``rel_threshold`` times the largest one.

    ``saturated`` is True when all k computed values pass, so the real count
    may be larger than k.
    """
    count = (S > rel_threshold * S[:, :1]).sum(dim=1)
    return count, count == S.shape[1]


def energy_dimension(
    S: torch.Tensor, frobenius: torch.Tensor, energy: float = 0.95
) -> tuple[torch.Tensor, torch.Tensor]:
    """Number of singular values needed to reach a fraction of ||J||_F^2.

    Approximate, because ||J||_F is estimated. ``saturated`` is True when the
    k computed values do not reach the fraction.
    """
    cumulative = S.square().cumsum(dim=1) / frobenius[:, None].square()
    below = (cumulative < energy).sum(dim=1)
    saturated = below == S.shape[1]
    return (below + 1).clamp(max=S.shape[1]), saturated


def twonn(embeddings: np.ndarray, discard_fraction: float = 0.1) -> float:
    """Intrinsic dimension with TwoNN (Facco et al., 2017)."""
    points = np.unique(np.asarray(embeddings, dtype=np.float64), axis=0)
    distances = NearestNeighbors(n_neighbors=3).fit(points).kneighbors(points)[0]
    # Column 0 is the point itself.
    log_ratio = np.sort(np.log(distances[:, 2] / distances[:, 1]))
    count = log_ratio.size
    kept = int(count * (1 - discard_fraction))
    log_ratio = log_ratio[:kept]
    # Line through the origin: -log(1 - F(mu)) = d log(mu).
    target = -np.log(1 - np.arange(1, kept + 1) / (count + 1))
    return float(log_ratio @ target / (log_ratio @ log_ratio))
