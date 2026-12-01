import math

import torch

from demiurgo.analysis.geodesic import (
    GeodesicConfig,
    optimize_geodesic,
    path_energies,
    straight_path,
)


def test_straight_line_is_the_geodesic_of_a_linear_decoder():
    torch.manual_seed(0)
    W = torch.randn(48, 12)
    decode = lambda z: z @ W.T
    start, end = torch.randn(2, 12), torch.randn(2, 12)
    reference = torch.randn(100, 12)
    config = GeodesicConfig(path_points=8, steps=100, density_weight=0.0)

    path, history = optimize_geodesic(decode, start, end, reference, 1.0, config)

    torch.testing.assert_close(path, straight_path(start, end, 8), atol=1e-3, rtol=0)
    # The straight line is already optimal; Adam only wobbles around it.
    assert (history[:, -1] <= history[:, 0] + 1e-3).all()


def test_data_term_bends_the_path_towards_the_data():
    torch.manual_seed(0)
    # Real embeddings on an arc of a circle; the straight chord crosses empty space.
    angles = torch.linspace(0, math.pi, 400)
    reference = torch.zeros(400, 12)
    reference[:, 0], reference[:, 1] = angles.cos(), angles.sin()
    start, end = reference[:1], reference[-1:]
    decode = lambda z: z  # every direction changes the "image" equally
    scale = 0.01

    straight = straight_path(start, end, 12)
    config = GeodesicConfig(path_points=12, steps=400, learning_rate=2.0, density_weight=1.0)
    path, _ = optimize_geodesic(decode, start, end, reference, scale, config)

    def distance_to_data(points):
        return torch.cdist(points[0], reference).min(dim=1).values.mean()

    assert distance_to_data(path) < 0.3 * distance_to_data(straight)
    image_energy, data_energy = path_energies(decode, path, reference, 10, scale)
    straight_image, straight_data = path_energies(decode, straight, reference, 10, scale)
    assert data_energy < straight_data
