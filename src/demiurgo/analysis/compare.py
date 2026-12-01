"""Compare the decoder Jacobians of two models through z_b = R z_a + t."""

from dataclasses import dataclass

import torch

from demiurgo.analysis.jacobian import jacobian_product, top_svd
from demiurgo.analysis.loading import ModelPair


@dataclass
class Alignment:
    R: torch.Tensor  # (d_b, d_a)
    t: torch.Tensor  # (d_b,)

    def __call__(self, z_a: torch.Tensor) -> torch.Tensor:
        return z_a @ self.R.to(z_a).T + self.t.to(z_a)


def fit_alignment(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    kind: str = "rotation",
    scale: bool = True,
    ridge: float = 0.0,
) -> Alignment:
    """Fit on paired embeddings of the same images.

    "rotation" is orthogonal Procrustes, with an optional global scale.
    "affine" is least squares with an optional ridge penalty.
    """
    z_a, z_b = z_a.double(), z_b.double()
    mean_a, mean_b = z_a.mean(dim=0), z_b.mean(dim=0)
    a, b = z_a - mean_a, z_b - mean_b

    if kind == "rotation":
        if a.shape[1] != b.shape[1]:
            raise ValueError("A rotation needs embeddings of the same size")
        U, S, Vt = torch.linalg.svd(b.T @ a)
        R = U @ Vt
        if scale:
            R = R * (S.sum() / a.square().sum())
    elif kind == "affine":
        if ridge > 0:
            identity = torch.eye(a.shape[1], dtype=a.dtype, device=a.device)
            R = torch.linalg.solve(a.T @ a + ridge * identity, a.T @ b).T
        else:
            R = torch.linalg.lstsq(a.cpu(), b.cpu(), driver="gelsd").solution.T
            R = R.to(a.device)
    else:
        raise ValueError("kind must be 'rotation' or 'affine'")

    return Alignment(R.float(), (mean_b - R @ mean_a).float())


def random_rotation(z_a: torch.Tensor, z_b: torch.Tensor, seed: int = 0) -> Alignment:
    """Control: a random rotation with the same means and global scale."""
    generator = torch.Generator().manual_seed(seed)
    gaussian = torch.randn(
        z_a.shape[1], z_a.shape[1], generator=generator, dtype=torch.float64
    )
    Q, upper = torch.linalg.qr(gaussian)
    Q = Q * upper.diagonal().sign()
    mean_a, mean_b = z_a.double().mean(dim=0), z_b.double().mean(dim=0)
    scale = (z_b.double() - mean_b).norm() / (z_a.double() - mean_a).norm()
    R = scale * Q.to(mean_a.device)
    return Alignment(R.float(), (mean_b - R @ mean_a).float())


def principal_angles(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Angles in degrees between the column spaces of two (B, D, k) bases."""
    first = torch.linalg.qr(first.double())[0]
    second = torch.linalg.qr(second.double())[0]
    cosines = torch.linalg.svdvals(first.transpose(1, 2) @ second)
    return torch.rad2deg(torch.acos(cosines.clamp(-1, 1))).float()


@torch.no_grad()
def compare_jacobians(
    pair_a: ModelPair,
    pair_b: ModelPair,
    alignment: Alignment,
    z_a: torch.Tensor,
    z_b: torch.Tensor | None = None,
    k: int = 10,
    n_probes: int = 64,
    oversample: int = 10,
    n_iter: int = 4,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Check J_B R = J_A at the points z_a (B, d_a).

    J_B is evaluated at R z_a + t, or at ``z_b`` if given (for example the
    embeddings of the same images under encoder B).

    Image angles compare the tangent spaces in pixels and do not depend on R.
    Latent angles compare V_A with R^-1 V_B, so they do test R.
    """
    z_a = z_a.to(pair_a.device)
    z_b = alignment(z_a) if z_b is None else z_b.to(pair_b.device)
    R = alignment.R.to(z_a)

    def relative_error(directions):
        """||J_B R X - J_A X|| / ||J_A X|| for directions X (B, d_a, p)."""
        from_a = jacobian_product(pair_a.decode, z_a, directions)
        from_b = jacobian_product(pair_b.decode, z_b, R @ directions)
        return (from_b - from_a).norm(dim=(1, 2)) / from_a.norm(dim=(1, 2))

    svd_a = top_svd(pair_a.decode, z_a, k, oversample, n_iter, seed)
    svd_b = top_svd(pair_b.decode, z_b, k, oversample, n_iter, seed)

    # Gaussian directions estimate the error over the whole Jacobian.
    generator = torch.Generator().manual_seed(seed + 1)
    probes = torch.randn(z_a.shape[1], n_probes, generator=generator).to(z_a)
    pulled_back = torch.linalg.pinv(R) @ svd_b.V

    result = {
        "relative_error": relative_error(probes.expand(z_a.shape[0], -1, -1)),
        "tangent_error": relative_error(svd_a.V),
        "image_angles": principal_angles(svd_a.U, svd_b.U),
        "latent_angles": principal_angles(svd_a.V, pulled_back),
        "singular_values_a": svd_a.S,
        "singular_values_b": svd_b.S,
        "residual_a": svd_a.residual.amax(dim=1),
        "residual_b": svd_b.residual.amax(dim=1),
    }
    return {name: value.cpu() for name, value in result.items()}
