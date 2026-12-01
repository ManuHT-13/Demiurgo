import pytest
import torch

from demiurgo.analysis.cache import cached
from demiurgo.analysis.loading import ModelPair
from demiurgo.analysis.walk import WalkConfig, project_to_neighbors, walk
from test_jacobian import SPECTRUM, LinearDecoder


def linear_pair():
    """The encoder inverts the linear decoder, so E(D(z)) = z."""
    decoder = LinearDecoder(SPECTRUM)
    inverse = torch.linalg.pinv(decoder.W)
    encoder = lambda images: images.flatten(1) @ inverse.T
    zero, one = torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1)
    return ModelPair(encoder, decoder, mean=zero, std=one)


def config(**changes):
    options = dict(n_steps=6, step_size=0.2, recompute_every=2, k=4)
    return WalkConfig(**{**options, **changes})


@pytest.mark.parametrize("direction", ["v1", "tracked"])
def test_walk_keeps_a_straight_line_in_a_linear_decoder(direction):
    pair = linear_pair()
    z0 = torch.randn(3, 12)

    result = walk(pair, z0, config(direction=direction))

    v1 = pair.decoder.V[:, 0]
    assert result["z"].shape == (7, 3, 12)
    assert (result["direction_cosine"][1:] > 0.999).all()
    torch.testing.assert_close((result["z"][-1] - z0).norm(dim=1), torch.full((3,), 1.2))
    torch.testing.assert_close(((result["z"][-1] - z0) @ v1).abs(), torch.full((3,), 1.2))
    # Moving 0.2 along v1 changes the image by 0.2 * s1 = 2 in L2 norm.
    torch.testing.assert_close(result["mse"][1:], torch.full((6, 3), 4 / 48))
    assert torch.isnan(result["mse"][0]).all()
    assert result["cycle_error"].max() < 1e-3


def test_image_step_mode_fixes_the_change_in_the_image():
    result = walk(linear_pair(), torch.randn(2, 12), config(step_mode="image"))

    change = (result["images"][1:] - result["images"][:-1]).flatten(2).norm(dim=2)
    torch.testing.assert_close(change, torch.full((6, 2), 0.2), rtol=1e-4, atol=0)


def test_norm_projection_keeps_the_initial_norm():
    z0 = torch.randn(3, 12)

    result = walk(linear_pair(), z0, config(projection="norm"))

    torch.testing.assert_close(result["z"].norm(dim=2), z0.norm(dim=1).expand(7, -1))
    assert (result["projection_shift"][1:] > 0).all()


def test_knn_projection_blends_towards_real_embeddings():
    reference = torch.randn(50, 12)
    z = torch.randn(4, 12)

    nearest = reference[torch.cdist(z, reference).argmin(dim=1)]
    torch.testing.assert_close(project_to_neighbors(z, reference, 1, 1.0), nearest)
    torch.testing.assert_close(project_to_neighbors(z, reference, 5, 0.0), z)
    full = project_to_neighbors(z, reference, 5, 1.0)
    half = project_to_neighbors(z, reference, 5, 0.5)
    torch.testing.assert_close(half, (z + full) / 2)


def test_walk_is_reproducible_and_cached(tmp_path):
    pair, z0 = linear_pair(), torch.randn(2, 12)
    reference = torch.randn(100, 12)
    calls = []

    def compute():
        calls.append(1)
        return walk(pair, z0, config(projection="knn"), reference=reference)

    first = cached(tmp_path, {"z0": z0}, compute)
    second = cached(tmp_path, {"z0": z0}, compute)
    again = compute()
    cached(tmp_path, {"z0": z0 + 1}, compute)

    assert len(calls) == 3
    assert (first["z"] == second["z"]).all()
    torch.testing.assert_close(torch.from_numpy(first["z"]), again["z"])


def test_data_tangent_walk_stays_on_the_plane_of_the_data():
    torch.manual_seed(0)
    pair = linear_pair()
    # Real embeddings on a 3-dimensional plane of the 12-dimensional space.
    plane = torch.linalg.qr(torch.randn(12, 3))[0]
    center = torch.randn(12)
    reference = center + torch.randn(500, 3) @ plane.T
    z0 = center + torch.randn(2, 3) @ plane.T
    settings = dict(tangent="data", tangent_neighbors=30, tangent_dim=3, projection="none")

    result = walk(pair, z0, config(**settings), reference=reference)

    offset = result["z"] - center
    off_plane = offset - offset @ plane @ plane.T
    assert off_plane.norm(dim=2).max() < 1e-4
    # The linear decoder is sensitive outside the plane too.
    assert (result["captured_energy"] < 0.9).all()
    assert (result["direction_cosine"][1:] > 0.999).all()


def test_output_folder_refuses_results_with_other_settings(tmp_path):
    from demiurgo.analysis.experiment import claim_output_dir

    claim_output_dir(tmp_path, {"walk": {"k": 32}})
    claim_output_dir(tmp_path, {"walk": {"k": 32}})
    with pytest.raises(ValueError, match="other settings"):
        claim_output_dir(tmp_path, {"walk": {"k": 10}})


def test_normal_projection_keeps_the_walk_moving():
    torch.manual_seed(0)
    pair = linear_pair()
    plane = torch.linalg.qr(torch.randn(12, 3))[0]
    center = torch.randn(12)
    reference = center + 3 * torch.randn(2000, 3) @ plane.T
    # Start slightly off the plane, so the projection has something to correct.
    z0 = center + torch.randn(2, 3) @ plane.T + 0.05 * torch.randn(2, 12)
    settings = dict(
        tangent="data", tangent_neighbors=60, tangent_dim=3, projection="normal",
        n_steps=10, recompute_every=5,
    )

    result = walk(pair, z0, config(**settings), reference=reference)

    # Only the part across the plane is removed: the walk keeps its pace.
    assert result["step_ratio"][2:].min() > 0.95
    assert (result["distance_from_start"].diff(dim=0)[1:] > 0).all()


def test_normal_projection_only_corrects_across_the_plane():
    from demiurgo.analysis.walk import project_across_plane

    torch.manual_seed(0)
    plane = torch.linalg.qr(torch.randn(12, 3))[0]
    reference = 5 * torch.randn(3000, 3) @ plane.T
    inside = torch.randn(4, 3) @ plane.T
    z = inside + 0.3 * torch.randn(4, 12)

    corrected = project_across_plane(z, reference, neighbors=200, dim=3, strength=1.0)
    unchanged = project_across_plane(z, reference, neighbors=200, dim=3, strength=0.0)

    across = corrected - corrected @ plane @ plane.T
    # The plane of the neighbors passes through their mean, which is not exactly
    # on z's own plane position, hence the tolerance.
    assert across.norm(dim=1).max() < 0.05
    torch.testing.assert_close(corrected @ plane, z @ plane, atol=0.05, rtol=0)
    torch.testing.assert_close(unchanged, z)
