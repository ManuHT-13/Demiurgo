import torch

from demiurgo.analysis.prune import (
    energy_count,
    ordered_bases,
    project,
    pruned_pair,
    tangent_directions,
)
from demiurgo.analysis.walk import WalkConfig, walk
from test_walk import linear_pair


def walk_linear(k=4):
    pair = linear_pair()
    config = WalkConfig(n_steps=4, step_size=0.2, k=k)
    return pair, walk(pair, torch.randn(3, 12), config)


def test_walk_finds_the_directions_of_a_linear_decoder():
    pair, result = walk_linear()

    values, vectors = tangent_directions(result["tangent_gram"], result["tangent_count"])

    # Every step sees the same Jacobian, so the average is V S^2 V^T.
    torch.testing.assert_close(values[:4].float(), pair.decoder.S[:4].square())
    assert values[4:].max() < 1e-6
    overlap = vectors[:, :4].float().T @ pair.decoder.V[:, :4]
    torch.testing.assert_close(torch.linalg.svdvals(overlap), torch.ones(4))
    # Squared singular values 100, 64, 25 and 9 add up to 50.5%, 82.8%, 95.5%
    # and 100% of the total.
    assert [energy_count(values, f) for f in (0.5, 0.8, 0.95, 0.99)] == [1, 2, 3, 4]


def test_bases_are_orthonormal_and_channel_bases_pick_single_channels():
    _, result = walk_linear()
    reference = torch.randn(300, 12) * torch.arange(1, 13)

    bases = ordered_bases(result["tangent_gram"], result["tangent_count"], reference)

    for basis in bases.values():
        torch.testing.assert_close(basis.T @ basis, torch.eye(12), atol=1e-5, rtol=0)
    assert bases["channels_variance"][:, 0].argmax() == 11
    assert set(bases["channels_walk"].abs().sum(dim=0).tolist()) == {1.0}
    z, mean = torch.randn(5, 12), reference.mean(dim=0)
    torch.testing.assert_close(project(z, mean, bases["random"]), z, atol=1e-5, rtol=0)


def test_pruned_pair_works_in_the_kept_coordinates():
    pair, result = walk_linear()
    basis = tangent_directions(result["tangent_gram"], result["tangent_count"])[1]
    basis = basis[:, :4].float()
    mean = torch.randn(12)
    reduced = pruned_pair(pair, mean, basis)
    u = torch.randn(5, 4)

    torch.testing.assert_close(reduced.decode(u), pair.decode(mean + u @ basis.T))
    torch.testing.assert_close(reduced.encode(reduced.decode(u)), u, atol=1e-4, rtol=0)

    pruned_walk = walk(reduced, u[:2], WalkConfig(n_steps=3, step_size=0.2, k=4))
    assert pruned_walk["z"].shape == (4, 2, 4)
    assert pruned_walk["tangent_gram"].shape == (4, 4)
    # The kept directions are the main ones, so almost nothing is lost.
    assert pruned_walk["captured_energy"].min() > 0.99
