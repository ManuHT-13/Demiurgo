import numpy as np
import pytest

from demiurgo.training.train_3dshapes_autoencoder import select_split_indices


def test_split_subset_is_reproducible_and_stays_within_source_split():
    indices = np.arange(100, 200)

    first = select_split_indices(indices, sample_count=12, seed=43, split_name="train")
    second = select_split_indices(indices, sample_count=12, seed=43, split_name="train")

    assert first.shape == (12,)
    assert np.unique(first).size == 12
    assert np.isin(first, indices).all()
    assert np.array_equal(first, second)
    assert np.array_equal(
        select_split_indices(indices, None, seed=43, split_name="train"),
        indices,
    )


def test_split_subset_rejects_sizes_outside_source_split():
    with pytest.raises(ValueError, match="train_sample_size"):
        select_split_indices(
            np.arange(5), sample_count=6, seed=43, split_name="train"
        )
