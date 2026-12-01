import torch

from demiurgo.analysis.compare import compare_jacobians, fit_alignment, random_rotation
from demiurgo.analysis.loading import ModelPair
from demiurgo.models.conv_decoder import ConvDecoder64


def pair_with(decoder):
    zero, one = torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1)
    return ModelPair(torch.nn.Identity(), decoder, mean=zero, std=one)


def related_models():
    """B is A seen through a known rotation and shift: D_B(R z + t) = D_A(z)."""
    torch.manual_seed(0)
    decoder = ConvDecoder64(latent_dim=8).eval().requires_grad_(False)
    R = torch.linalg.qr(torch.randn(8, 8))[0]
    t = torch.randn(8)
    rotated = lambda z: decoder((z - t) @ R)
    z_a = torch.randn(200, 8)
    return pair_with(decoder), pair_with(rotated), z_a, z_a @ R.T + t, R, t


def test_fit_alignment_recovers_rotation_and_affine_maps():
    _, _, z_a, z_b, R, t = related_models()

    for kind in ("rotation", "affine"):
        alignment = fit_alignment(z_a, z_b, kind=kind)
        torch.testing.assert_close(alignment.R, R, atol=1e-4, rtol=0)
        torch.testing.assert_close(alignment.t, t, atol=1e-4, rtol=0)


def test_related_decoders_have_matching_jacobians():
    pair_a, pair_b, z_a, z_b, _, _ = related_models()
    alignment = fit_alignment(z_a, z_b)

    matched = compare_jacobians(pair_a, pair_b, alignment, z_a[:3], k=4)
    control = compare_jacobians(
        pair_a, pair_b, random_rotation(z_a, z_b), z_a[:3], z_b=z_b[:3], k=4
    )

    assert matched["relative_error"].max() < 1e-3
    assert matched["tangent_error"].max() < 1e-3
    assert matched["image_angles"].max() < 1
    assert matched["latent_angles"].max() < 1
    # With a wrong R the images' tangent spaces still match, the latent ones not.
    assert control["image_angles"].max() < 1
    assert control["latent_angles"].max() > 20
    assert control["relative_error"].min() > 0.3
