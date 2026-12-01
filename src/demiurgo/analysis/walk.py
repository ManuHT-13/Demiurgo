"""Walk in latent space along the main tangent direction of the decoder."""

from dataclasses import dataclass

import torch

from demiurgo.analysis.jacobian import SVDResult, frobenius_norm, jacobian_product, top_svd
from demiurgo.analysis.loading import ModelPair


@dataclass
class WalkConfig:
    n_steps: int = 40
    # "latent": step length is step_size times the typical distance between a
    # real embedding and its nearest neighbor (1 if there is no reference).
    # "image": step_size is the L2 change of the image, to first order.
    step_mode: str = "latent"
    step_size: float = 0.5
    recompute_every: int = 5
    # "v1": first singular vector. "tracked": the previous direction projected
    # onto the top-k subspace, which is stable when s1 and s2 are similar.
    direction: str = "v1"
    # "none", "norm" (keep the norm of z0), "knn" (move towards neighbors) or
    # "normal" (move towards the neighbors only across the local data plane:
    # z = z' + normal_strength (I - U U^T)(m - z'), with U and m the local
    # PCA basis and mean of the tangent_neighbors nearest real embeddings).
    # "knn" also pulls back along the walk and can freeze it at a fixed point.
    projection: str = "none"
    project_every: int = 1
    knn: int = 10
    # 0 leaves z unchanged and 1 replaces it with the neighbor average.
    knn_blend: float = 0.5
    normal_strength: float = 1.0
    # "decoder": the directions in which the decoder changes the image most,
    # over the whole latent space. They may point away from the real data.
    # "data": the same, but only among the directions along which the nearby
    # real embeddings spread (a local PCA of tangent_neighbors neighbors, kept
    # to tangent_dim directions). The walk then follows the data manifold.
    tangent: str = "decoder"
    tangent_neighbors: int = 50
    tangent_dim: int = 10
    k: int = 10
    oversample: int = 10
    n_iter: int = 4
    n_probes: int = 32
    seed: int = 0

    def __post_init__(self) -> None:
        if self.step_mode not in ("latent", "image"):
            raise ValueError("step_mode must be 'latent' or 'image'")
        if self.direction not in ("v1", "tracked"):
            raise ValueError("direction must be 'v1' or 'tracked'")
        if self.projection not in ("none", "norm", "knn", "normal"):
            raise ValueError("projection must be 'none', 'norm', 'knn' or 'normal'")
        if min(self.recompute_every, self.project_every, self.knn) < 1:
            raise ValueError("recompute_every, project_every and knn must be >= 1")
        if not 0 <= self.knn_blend <= 1 or not 0 <= self.normal_strength <= 1:
            raise ValueError("knn_blend and normal_strength must be in [0, 1]")
        if self.tangent not in ("decoder", "data"):
            raise ValueError("tangent must be 'decoder' or 'data'")
        if not 1 <= self.tangent_dim < self.tangent_neighbors:
            raise ValueError("tangent_dim must be in [1, tangent_neighbors)")


def typical_neighbor_distance(reference: torch.Tensor, sample_size: int = 1000) -> float:
    """Median distance from a reference embedding to its nearest neighbor."""
    sample = reference[:sample_size]
    distances = torch.cdist(sample, reference)
    # The smallest distance is the point itself.
    return float(distances.topk(2, largest=False).values[:, 1].median())


def project_to_neighbors(
    z: torch.Tensor, reference: torch.Tensor, knn: int, blend: float
) -> torch.Tensor:
    """Blend z with a weighted average of its nearest real embeddings.

    Closer neighbors weigh more. With knn=1 and blend=1, z snaps to the
    nearest neighbor.
    """
    distances, indices = torch.cdist(z, reference).topk(knn, largest=False)
    bandwidth = distances[:, -1:].clamp_min(1e-12)
    weights = torch.softmax(-(distances / bandwidth).square(), dim=1)
    average = (weights[..., None] * reference[indices]).sum(dim=1)
    return (1 - blend) * z + blend * average


def local_data_basis(
    z: torch.Tensor, reference: torch.Tensor, neighbors: int, dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Main directions (B, d, dim) and mean (B, d) of the real embeddings
    nearest to each z."""
    indices = torch.cdist(z, reference).topk(neighbors, largest=False).indices
    nearby = reference[indices]
    mean = nearby.mean(dim=1)
    directions = torch.linalg.svd(nearby - mean[:, None], full_matrices=False)[2]
    return directions[:, :dim].transpose(1, 2), mean


def project_across_plane(
    z: torch.Tensor, reference: torch.Tensor, neighbors: int, dim: int, strength: float
) -> torch.Tensor:
    """Pull z towards its neighbors' mean, removing only the part of the pull
    that lies along their local plane, so the walk is not undone."""
    basis, mean = local_data_basis(z, reference, neighbors, dim)
    pull = mean - z
    along = (basis @ (basis.transpose(1, 2) @ pull[..., None]))[..., 0]
    return z + strength * (pull - along)


def tangent_svd(pair, z, config, reference) -> SVDResult:
    """Top singular triplets of the decoder Jacobian at z.

    With tangent "data", the Jacobian is restricted to the local data basis T:
    the SVD is that of J T, and V is mapped back to latent directions.
    """
    if config.tangent == "decoder":
        return top_svd(pair.decode, z, config.k, config.oversample, config.n_iter, config.seed)
    basis = local_data_basis(z, reference, config.tangent_neighbors, config.tangent_dim)[0]

    def decode_along_basis(coordinates):
        return pair.decode(z + (basis @ coordinates[..., None])[..., 0])

    origin = torch.zeros(z.shape[0], config.tangent_dim, device=z.device)
    svd = top_svd(
        decode_along_basis, origin, min(config.k, config.tangent_dim),
        config.oversample, config.n_iter, config.seed,
    )
    return SVDResult(svd.U, svd.S, basis @ svd.V, svd.residual)


def _next_direction(svd, previous, mode: str) -> torch.Tensor:
    if previous is None:
        return svd.V[..., 0]
    if mode == "tracked":
        weights = svd.V.transpose(1, 2) @ previous[..., None]
        direction = (svd.V @ weights)[..., 0]
        return torch.nn.functional.normalize(direction, dim=1)
    direction = svd.V[..., 0]
    agreement = (direction * previous).sum(dim=1, keepdim=True)
    return torch.where(agreement < 0, -direction, direction)


@torch.no_grad()
def walk(
    pair: ModelPair,
    z0: torch.Tensor,
    config: WalkConfig,
    reference: torch.Tensor | None = None,
    perceptual=None,
) -> dict[str, torch.Tensor]:
    """Run one walk from each row of z0 (B, d).

    ``reference`` holds real embeddings (N, d). ``perceptual(a, b)`` returns
    one distance per image pair, for example LPIPS.

    Every returned tensor has shape (n_steps + 1, B, ...), except two. Metrics
    that compare with the previous step are NaN at step 0. The spectrum is
    measured at every step, even when the walking direction is only updated
    every few steps.

    The two exceptions add up all the points and steps: ``tangent_gram`` (d, d)
    is the sum of V S^2 V^T and ``tangent_count`` the number of terms. Their
    ratio shows which latent directions the decoder uses along the walks.
    """
    if reference is None and (config.projection in ("knn", "normal") or config.tangent == "data"):
        raise ValueError("knn projection and data tangents need reference embeddings")
    z = z0.to(pair.device)
    scale = 1.0
    if reference is not None:
        reference = reference.to(pair.device)
        scale = typical_neighbor_distance(reference)
    initial_norm = z.norm(dim=1, keepdim=True)
    missing = torch.full((z.shape[0],), float("nan"), device=pair.device)

    records = []
    direction = None
    previous = None
    shift = torch.zeros_like(missing)
    planned = None
    tangent_gram = torch.zeros(
        z.shape[1], z.shape[1], dtype=torch.float64, device=pair.device
    )
    for step in range(config.n_steps + 1):
        svd = tangent_svd(pair, z, config, reference)
        V, S = svd.V.double(), svd.S.double()
        tangent_gram += torch.einsum("bik,bk,bjk->ij", V, S.square(), V)
        old_direction = direction
        if step % config.recompute_every == 0:
            direction = _next_direction(svd, direction, config.direction)

        image = pair.decode(z)
        activations = pair.encode(image)
        jacobian_norm = frobenius_norm(pair.decode, z, config.n_probes, config.seed + 1)
        record = {
            "z": z,
            "images": image,
            "singular_values": svd.S,
            "residual": svd.residual.amax(dim=1),
            "jacobian_norm": jacobian_norm,
            # Share of ||J||_F^2 held by the computed directions. With tangent
            # "decoder", well below 1 means k is too small. With "data", it is
            # the share of the decoder's sensitivity that lies along the data.
            "captured_energy": svd.S.square().sum(dim=1) / jacobian_norm.square(),
            "direction": direction,
            "activations": activations,
            "cycle_error": (activations - z).norm(dim=1),
            # avgpool embeddings are never negative, so this shows z leaving
            # the range of real embeddings.
            "negative_fraction": (z < 0).float().mean(dim=1),
            "projection_shift": shift,
            "distance_from_start": (z - z0.to(z)).norm(dim=1),
            # Distance to the closest real embedding, in units of the typical
            # distance between real neighbors: how far the walk is from data.
            "nearest_real_distance": (
                torch.cdist(z, reference).min(dim=1).values / scale
                if reference is not None else missing
            ),
        }
        if previous is None:
            for name in ("step_norm", "mse", "lpips", "ppl_mse", "ppl_lpips"):
                record[name] = missing
            record["sigma_change"] = missing
            record["direction_cosine"] = missing
            record["step_ratio"] = missing
            record["progress_ratio"] = missing
        else:
            step_norm = (z - previous["z"]).norm(dim=1)
            mse = (image - previous["images"]).square().mean(dim=(1, 2, 3))
            lpips = missing
            if perceptual is not None:
                lpips = perceptual(previous["images"], image).reshape(-1)
            squared_step = step_norm.square().clamp_min(1e-12)
            old_values = previous["singular_values"]
            record.update(
                step_norm=step_norm,
                mse=mse,
                lpips=lpips,
                ppl_mse=mse / squared_step,
                ppl_lpips=lpips / squared_step,
                sigma_change=(svd.S - old_values).norm(dim=1) / old_values.norm(dim=1),
                direction_cosine=(direction * old_direction).sum(dim=1),
                # Actual move over planned step: near 1 means the projection
                # does not undo the walk.
                step_ratio=step_norm / planned,
                # Only the move along the walking direction, without the part
                # added by the projection.
                progress_ratio=((z - previous["z"]) * old_direction).sum(dim=1) / planned,
            )
        records.append({name: value.cpu() for name, value in record.items()})
        previous = record

        if step == config.n_steps:
            break
        if config.step_mode == "latent":
            length = config.step_size * scale
        else:
            speed = jacobian_product(pair.decode, z, direction[..., None])
            length = config.step_size / speed.norm(dim=1).clamp_min(1e-12)
        planned = torch.as_tensor(length, device=z.device).reshape(-1).expand(z.shape[0])
        z = z + length * direction

        moved = z
        if (step + 1) % config.project_every == 0:
            if config.projection == "norm":
                z = z * initial_norm / z.norm(dim=1, keepdim=True)
            elif config.projection == "knn":
                z = project_to_neighbors(z, reference, config.knn, config.knn_blend)
            elif config.projection == "normal":
                z = project_across_plane(
                    z, reference, config.tangent_neighbors, config.tangent_dim,
                    config.normal_strength,
                )
        shift = (z - moved).norm(dim=1)

    result = {name: torch.stack([r[name] for r in records]) for name in records[0]}
    result["tangent_gram"] = tangent_gram.cpu()
    result["tangent_count"] = torch.tensor(float(len(records) * z.shape[0]))
    return result
