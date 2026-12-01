"""Shortest paths between two embeddings under the metric of the decoder.

A path z_0 = a, ..., z_N = b is optimized to minimize

    E = E_image / E_image(straight) + density_weight * E_data / L(straight)

    E_image = N * sum ||D(z_{i+1}) - D(z_i)||^2
    E_data  = N * sum h(m_i) ||z_{i+1} - z_i||^2

where m_i is the middle of each segment and h(m) = (d_k(m) / scale)^2, with
d_k the mean distance to the k nearest real embeddings. E_image is the energy of
the metric J^T J that the decoder induces: a short path barely changes the
image. E_data makes paths through regions without data expensive (Arvanitidis
et al., 2018, "Latent space oddity").

E_image is divided by its value on the straight line. E_data is divided by
L(straight) = N * sum ||z_{i+1} - z_i||^2, its value if the straight line ran
through the data (h = 1). Dividing it by its own value on the straight line
would make its weight depend on how far from the data the straight line is.
density_weight has no units; 0 gives the decoder metric alone.
"""

from dataclasses import dataclass

import torch


@dataclass
class GeodesicConfig:
    path_points: int = 16
    steps: int = 300
    # Length of an optimizer step for each point, in units of the typical
    # distance between neighboring real embeddings.
    learning_rate: float = 0.05
    neighbors: int = 10
    density_weight: float = 1.0


def straight_path(start: torch.Tensor, end: torch.Tensor, points: int) -> torch.Tensor:
    """Evenly spaced points (B, points, d) on the segments from start to end."""
    t = torch.linspace(0, 1, points, device=start.device)
    return start[:, None] + t[None, :, None] * (end - start)[:, None]


def data_penalty(points: torch.Tensor, reference: torch.Tensor, neighbors: int, scale: float):
    """(d_k / scale)^2 for each point: about 1 inside the data, large outside."""
    distances = torch.cdist(points, reference).topk(neighbors, largest=False).values
    return (distances.mean(dim=1) / scale).square()


def path_energies(decode, path, reference, neighbors, scale):
    """E_image and E_data of each path (B, n, d)."""
    batch, points, dim = path.shape
    images = decode(path.reshape(-1, dim)).reshape(batch, points, -1)
    image_energy = images.diff(dim=1).square().sum(dim=(1, 2)) * (points - 1)
    middles = (path[:, 1:] + path[:, :-1]) / 2
    penalty = data_penalty(middles.reshape(-1, dim), reference, neighbors, scale)
    lengths = path.diff(dim=1).square().sum(dim=2)
    data_energy = (penalty.reshape(batch, points - 1) * lengths).sum(dim=1) * (points - 1)
    return image_energy, data_energy


def optimize_geodesic(decode, start, end, reference, scale, config: GeodesicConfig):
    """Optimize the inner points of each path; the ends stay fixed.

    Returns the paths (B, n, d) and the energy of each path at every step.
    """
    initial = straight_path(start, end, config.path_points)
    with torch.no_grad():
        image_scale = path_energies(decode, initial, reference, config.neighbors, scale)[0]
        data_scale = initial.diff(dim=1).square().sum(dim=(1, 2)) * (config.path_points - 1)
    inner = initial[:, 1:-1].clone().requires_grad_(True)
    # Adam moves every coordinate by about lr, so a step has length lr * sqrt(d).
    # Dividing by sqrt(d) makes learning_rate the length of a step.
    step = config.learning_rate * scale / start.shape[1] ** 0.5
    optimizer = torch.optim.Adam([inner], lr=step)
    history = []
    for _ in range(config.steps):
        path = torch.cat([start[:, None], inner, end[:, None]], dim=1)
        image_energy, data_energy = path_energies(
            decode, path, reference, config.neighbors, scale
        )
        energy = image_energy / image_scale
        if config.density_weight > 0:
            energy = energy + config.density_weight * data_energy / data_scale
        optimizer.zero_grad()
        energy.sum().backward()
        optimizer.step()
        history.append(energy.detach())
    path = torch.cat([start[:, None], inner.detach(), end[:, None]], dim=1)
    return path, torch.stack(history, dim=1)


@torch.no_grad()
def path_metrics(pair, path, reference, scale, real_path=None) -> dict:
    """Measures of each path (B, n, d), one value per path.

    ``real_path`` (B, m, d) holds the embeddings of the real images between
    the two ends, when they are known.
    """
    batch, points, dim = path.shape
    flat = path.reshape(-1, dim)
    images = pair.decode(flat)
    jumps = images.reshape(batch, points, -1).diff(dim=1).norm(dim=2)
    nearest = torch.cdist(flat, reference).min(dim=1).values.reshape(batch, points) / scale
    cycle = (pair.encode(images) - flat).norm(dim=1).reshape(batch, points)
    metrics = {
        # Total change of the image along the path (L2 between frames).
        "image_length": jumps.sum(dim=1),
        "latent_length": path.diff(dim=1).norm(dim=2).sum(dim=1),
        # Largest change between frames over the average one: 1 is uniform.
        "jump_ratio": jumps.max(dim=1).values / jumps.mean(dim=1),
        "data_distance_mean": nearest.mean(dim=1),
        "data_distance_max": nearest.max(dim=1).values,
        "cycle_error_mean": cycle.mean(dim=1),
    }
    if real_path is not None:
        to_real = torch.cdist(path, real_path).min(dim=2).values / scale
        metrics["real_path_distance"] = to_real.mean(dim=1)
    return metrics
