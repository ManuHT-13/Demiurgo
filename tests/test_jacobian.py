import numpy as np
import torch

from demiurgo.analysis.dimension import energy_dimension, local_dimension, twonn
from demiurgo.analysis.jacobian import frobenius_norm, top_svd
from demiurgo.models.conv_decoder import ConvDecoder64


class LinearDecoder(torch.nn.Module):
    """D(z) = W z, with W = U diag(s) V^T, so the Jacobian is known."""

    def __init__(self, singular_values, seed=0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        latent_dim = len(singular_values)
        U = torch.linalg.qr(torch.randn(48, latent_dim, generator=generator))[0]
        V = torch.linalg.qr(torch.randn(latent_dim, latent_dim, generator=generator))[0]
        self.U, self.V = U, V
        self.S = torch.tensor(singular_values)
        self.W = U @ torch.diag(self.S) @ V.T

    def forward(self, z):
        return (z @ self.W.T).reshape(-1, 3, 4, 4)


SPECTRUM = [10.0, 8.0, 5.0, 3.0] + [0.05] * 8


def test_linear_decoder_singular_values_and_subspaces():
    decoder = LinearDecoder(SPECTRUM)
    z = torch.randn(3, 12)

    svd = top_svd(decoder, z, k=4, oversample=4)

    torch.testing.assert_close(svd.S, decoder.S[:4].expand(3, -1))
    for point in range(3):
        # |cosine| ignores the arbitrary sign of each singular vector.
        torch.testing.assert_close(
            (svd.V[point].T @ decoder.V[:, :4]).abs(), torch.eye(4), rtol=0, atol=1e-4
        )
        torch.testing.assert_close(
            (svd.U[point].T @ decoder.U[:, :4]).abs(), torch.eye(4), rtol=0, atol=1e-4
        )
    assert svd.residual.max() < 1e-4


def test_frobenius_norm_and_dimensions():
    decoder = LinearDecoder(SPECTRUM)
    z = torch.randn(2, 12)

    norm = frobenius_norm(decoder, z, n_probes=2000)
    torch.testing.assert_close(norm, decoder.S.norm().expand(2), rtol=0.05, atol=0)

    S = top_svd(decoder, z, k=6).S
    count, saturated = local_dimension(S, rel_threshold=0.05)
    assert count.tolist() == [4, 4] and not saturated.any()
    count, saturated = energy_dimension(S, decoder.S.norm().expand(2), energy=0.9)
    assert count.tolist() == [3, 3] and not saturated.any()
    assert local_dimension(S[:, :3])[1].all()


def test_conv_decoder_matches_full_jacobian():
    torch.manual_seed(0)
    decoder = ConvDecoder64(latent_dim=6).double().eval().requires_grad_(False)
    z = torch.randn(2, 6, dtype=torch.float64)

    svd = top_svd(decoder, z, k=6)

    for point in range(2):
        full = torch.autograd.functional.jacobian(
            lambda latent: decoder(latent[None]).flatten(), z[point]
        )
        expected = torch.linalg.svdvals(full)
        torch.testing.assert_close(svd.S[point], expected)
        torch.testing.assert_close(
            full @ svd.V[point], svd.U[point] * svd.S[point]
        )


def test_batching_does_not_change_the_result():
    torch.manual_seed(0)
    decoder = ConvDecoder64(latent_dim=16).eval().requires_grad_(False)
    z = torch.randn(3, 16)

    together = top_svd(decoder, z, k=3, n_iter=2)
    alone = top_svd(decoder, z[1:2], k=3, n_iter=2)

    torch.testing.assert_close(together.S[1:2], alone.S, rtol=1e-4, atol=1e-5)


def test_twonn_recovers_the_dimension_of_a_flat_manifold():
    rng = np.random.default_rng(0)
    points = rng.uniform(size=(4000, 3)) @ rng.normal(size=(3, 20))

    assert abs(twonn(points) - 3) < 0.4
