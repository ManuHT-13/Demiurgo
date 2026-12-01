"""Lazy HDF5 access, factor encoding, and reusable splits for 3D Shapes."""

import hashlib
import json
import os
import tempfile
import ctypes
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


FACTOR_COLUMNS = (
    "floor_hue",
    "wall_hue",
    "object_hue",
    "scale",
    "shape",
    "orientation",
)


def inspect_hdf5(h5_path: str | Path) -> dict:
    """Validate the HDF5 structure and report the observed factor values."""
    with h5py.File(h5_path, "r") as h5_file:
        if "images" not in h5_file or "labels" not in h5_file:
            raise ValueError("Expected HDF5 datasets named 'images' and 'labels'")

        images = h5_file["images"]
        labels = h5_file["labels"]
        if len(images.shape) != 4 or images.shape[1:] != (64, 64, 3):
            raise ValueError(f"Expected images with shape (N, 64, 64, 3), got {images.shape}")
        if images.dtype != np.dtype("uint8"):
            raise ValueError(f"Expected uint8 images, got {images.dtype}")
        if labels.shape != (images.shape[0], len(FACTOR_COLUMNS)):
            raise ValueError(
                f"Expected labels with shape (N, 6), got {labels.shape}"
            )

        factors = {}
        for column, factor_name in enumerate(FACTOR_COLUMNS):
            values = np.unique(labels[:, column])
            factors[factor_name] = {
                "num_values": int(values.size),
                "min": float(values.min()),
                "max": float(values.max()),
                "values": values.tolist(),
            }

        return {
            "images_shape": list(images.shape),
            "images_dtype": str(images.dtype),
            "labels_shape": list(labels.shape),
            "labels_dtype": str(labels.dtype),
            "factors": factors,
        }


def read_factor_values(h5_path: str | Path, factor: str) -> np.ndarray:
    """Read one latent-factor column without loading image data."""
    if factor not in FACTOR_COLUMNS:
        raise ValueError(f"Unknown factor {factor!r}; choose from {FACTOR_COLUMNS}")

    with h5py.File(h5_path, "r") as h5_file:
        if "labels" not in h5_file:
            raise ValueError("Expected an HDF5 dataset named 'labels'")
        labels = h5_file["labels"]
        if labels.ndim != 2 or labels.shape[1] != len(FACTOR_COLUMNS):
            raise ValueError(f"Expected labels with six columns, got {labels.shape}")
        return np.asarray(labels[:, FACTOR_COLUMNS.index(factor)])


def available_ram_bytes() -> int:
    """Return currently available physical RAM on Windows or POSIX systems."""
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("Could not query available physical memory")
        return int(status.ullAvailPhys)

    available_pages = os.sysconf("SC_AVPHYS_PAGES")
    page_size = os.sysconf("SC_PAGE_SIZE")
    return int(available_pages * page_size)


def load_images_uint8(
    h5_path: str | Path,
    max_available_fraction: float = 0.6,
    indices: np.ndarray | None = None,
    block_size: int = 4096,
) -> torch.Tensor:
    """Read HDF5 images into a CPU uint8 tensor.

    With ``indices`` (strictly increasing), only those images are kept: position
    i of the result is image ``indices[i]``. The file is then read in blocks, so
    the whole dataset is never held in memory.
    """
    if not 0 < max_available_fraction <= 1:
        raise ValueError("max_available_fraction must be in (0, 1]")

    with h5py.File(h5_path, "r") as h5_file:
        if "images" not in h5_file:
            raise ValueError("Expected an HDF5 dataset named 'images'")
        image_dataset = h5_file["images"]
        if image_dataset.dtype != np.dtype("uint8"):
            raise ValueError(f"Expected uint8 images, got {image_dataset.dtype}")
        total_count = image_dataset.shape[0]
        if indices is not None:
            indices = np.asarray(indices, dtype=np.int64)
            if indices.ndim != 1 or indices.size == 0 or np.any(np.diff(indices) <= 0):
                raise ValueError("indices must be a strictly increasing 1D array")
            if indices[0] < 0 or indices[-1] >= total_count:
                raise ValueError("indices contain out-of-range values")
        kept_count = total_count if indices is None else indices.size
        image_shape = image_dataset.shape[1:]
        required_bytes = int(kept_count * np.prod(image_shape, dtype=np.int64))
        available_bytes = available_ram_bytes()
        if required_bytes > available_bytes * max_available_fraction:
            raise MemoryError(
                f"Images require {required_bytes / 1024**3:.2f} GiB, but only "
                f"{available_bytes / 1024**3:.2f} GiB RAM is available; "
                f"the configured limit is {max_available_fraction:.0%} of available RAM"
            )
        if kept_count == total_count:
            image_array = image_dataset[:]
        else:
            image_array = np.empty((kept_count, *image_shape), dtype=np.uint8)
            for start in range(0, total_count, block_size):
                first, last = np.searchsorted(indices, (start, start + block_size))
                if last > first:
                    block = image_dataset[start : start + block_size]
                    image_array[first:last] = block[indices[first:last] - start]

    return torch.from_numpy(image_array)


def encode_factor_values(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map sorted unique factor values to contiguous class indices."""
    if not np.isfinite(values).all():
        raise ValueError("Factor labels contain non-finite values")
    class_values = np.unique(values)
    if class_values.size < 2:
        raise ValueError("Classification requires at least two factor values")
    return class_values, np.searchsorted(class_values, values).astype(np.int64)


def factor_codes(h5_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Class index of every factor for every image (N, 6), and the number of
    values of each factor.

    The images are stored in grid order, so the index of an image is its codes
    in mixed radix; this is checked.
    """
    with h5py.File(h5_path, "r") as h5_file:
        labels = h5_file["labels"][:]
    codes = np.stack(
        [np.unique(labels[:, i], return_inverse=True)[1] for i in range(len(FACTOR_COLUMNS))],
        axis=1,
    )
    sizes = codes.max(axis=0) + 1
    if not np.array_equal(np.ravel_multi_index(codes.T, sizes), np.arange(len(codes))):
        raise ValueError("The HDF5 images are not stored in factor grid order")
    return codes, sizes


def load_or_create_random_train_labels(
    labels_path: str | Path,
    correct_class_indices: np.ndarray,
    train_indices: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Randomize balanced training targets while preserving correct eval labels."""
    labels_path = Path(labels_path)
    correct_labels = np.asarray(correct_class_indices, dtype=np.int64)
    train_indices = np.asarray(train_indices, dtype=np.int64)
    class_values = np.unique(correct_labels)
    if not np.array_equal(class_values, np.arange(class_values.size)):
        raise ValueError("Correct class indices must be contiguous and start at zero")
    if train_indices.size == 0:
        raise ValueError("Training indices must not be empty")
    if train_indices.min() < 0 or train_indices.max() >= correct_labels.size:
        raise ValueError("Training indices contain out-of-range values")
    if np.unique(train_indices).size != train_indices.size:
        raise ValueError("Training indices contain duplicates")

    labels_hash = hashlib.sha256(correct_labels.tobytes()).hexdigest()
    train_hash = hashlib.sha256(train_indices.tobytes()).hexdigest()
    metadata = {
        "mode": "balanced_random_train_labels",
        "seed": int(seed),
        "sample_count": int(correct_labels.size),
        "class_count": int(class_values.size),
        "correct_labels_sha256": labels_hash,
        "train_indices_sha256": train_hash,
    }

    if labels_path.exists():
        with np.load(labels_path, allow_pickle=False) as archive:
            saved_metadata = json.loads(str(archive["metadata"].item()))
            labels = archive["labels"].astype(np.int64, copy=True)
        if saved_metadata != metadata:
            raise ValueError(
                f"Existing random-label metadata does not match this run: {labels_path}"
            )
        if labels.shape != correct_labels.shape:
            raise ValueError("Saved random labels have an invalid shape")
    else:
        labels = correct_labels.copy()
        rng = np.random.default_rng(seed)
        random_train_labels = np.arange(train_indices.size, dtype=np.int64)
        random_train_labels %= class_values.size
        rng.shuffle(random_train_labels)
        labels[train_indices] = random_train_labels

        labels_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=labels_path.parent,
                prefix=f"{labels_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                np.savez(
                    temporary_file,
                    labels=labels.astype(np.uint8),
                    metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
                )
            os.replace(temporary_path, labels_path)
            temporary_path = None
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    train_mask = np.zeros(correct_labels.size, dtype=bool)
    train_mask[train_indices] = True
    if not np.array_equal(labels[~train_mask], correct_labels[~train_mask]):
        raise ValueError("Validation/test labels must remain the correct class labels")
    expected_counts = np.full(
        class_values.size, train_indices.size // class_values.size, dtype=np.int64
    )
    expected_counts[: train_indices.size % class_values.size] += 1
    if not np.array_equal(
        np.bincount(labels[train_indices], minlength=class_values.size), expected_counts
    ):
        raise ValueError("Random training labels are not balanced across classes")

    return labels


def _validate_split_indices(
    splits: dict[str, np.ndarray], sample_count: int
) -> None:
    combined = np.concatenate([splits[name] for name in ("train", "val", "test")])
    if combined.size != sample_count:
        raise ValueError("Saved split does not cover every dataset sample exactly once")
    if np.unique(combined).size != sample_count:
        raise ValueError("Saved split contains duplicate sample indices")
    if combined.min() < 0 or combined.max() >= sample_count:
        raise ValueError("Saved split contains out-of-range sample indices")


def load_or_create_train_subset(
    subset_path: str | Path,
    train_indices: np.ndarray,
    sample_count: int,
    seed: int,
) -> np.ndarray:
    """Select a reproducible train-only subset and persist its sample indices."""
    subset_path = Path(subset_path)
    full_train_indices = np.asarray(train_indices, dtype=np.int64)
    if sample_count < 1 or sample_count > full_train_indices.size:
        raise ValueError(
            f"train subset size must be in [1, {full_train_indices.size}]"
        )
    if np.unique(full_train_indices).size != full_train_indices.size:
        raise ValueError("Full training indices contain duplicates")

    train_hash = hashlib.sha256(full_train_indices.tobytes()).hexdigest()
    metadata = {
        "seed": int(seed),
        "full_train_count": int(full_train_indices.size),
        "subset_count": int(sample_count),
        "full_train_indices_sha256": train_hash,
    }

    if subset_path.exists():
        with np.load(subset_path, allow_pickle=False) as archive:
            saved_metadata = json.loads(str(archive["metadata"].item()))
            subset_indices = archive["indices"].astype(np.int64, copy=True)
        if saved_metadata != metadata:
            raise ValueError(
                f"Existing train-subset metadata does not match this run: {subset_path}"
            )
        if subset_indices.size != sample_count:
            raise ValueError("Saved train subset has an invalid size")
    else:
        rng = np.random.default_rng(seed)
        subset_indices = rng.choice(
            full_train_indices, size=sample_count, replace=False
        ).astype(np.int64, copy=False)
        subset_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=subset_path.parent,
                prefix=f"{subset_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                np.savez(
                    temporary_file,
                    indices=subset_indices,
                    metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
                )
            os.replace(temporary_path, subset_path)
            temporary_path = None
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    if np.unique(subset_indices).size != subset_indices.size:
        raise ValueError("Saved train subset contains duplicate indices")
    if not np.isin(subset_indices, full_train_indices).all():
        raise ValueError("Saved train subset contains indices outside the train split")
    return subset_indices


def load_or_create_split(
    split_path: str | Path,
    class_indices: np.ndarray,
    class_values: np.ndarray,
    factor: str,
    seed: int,
    train_fraction: float,
    val_fraction: float,
    test_fraction: float,
) -> dict[str, np.ndarray]:
    """Load a compatible saved split or create a deterministic stratified split."""
    split_path = Path(split_path)
    fractions = (train_fraction, val_fraction, test_fraction)
    if any(fraction <= 0 or fraction >= 1 for fraction in fractions):
        raise ValueError("Each split fraction must be strictly between zero and one")
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("Train, validation, and test fractions must sum to one")

    values_for_hash = np.asarray(class_indices, dtype=np.int64)
    label_hash = hashlib.sha256(values_for_hash.tobytes()).hexdigest()
    metadata = {
        "factor": factor,
        "seed": int(seed),
        "fractions": list(fractions),
        "sample_count": int(class_indices.size),
        "class_values": class_values.tolist(),
        "encoded_labels_sha256": label_hash,
    }

    if split_path.exists():
        with np.load(split_path, allow_pickle=False) as archive:
            saved_metadata = json.loads(str(archive["metadata"].item()))
            if saved_metadata != metadata:
                raise ValueError(
                    f"Existing split metadata does not match this run: {split_path}. "
                    "Use a new split_path to create a different split."
                )
            splits = {
                name: archive[name].astype(np.int64, copy=True)
                for name in ("train", "val", "test")
            }
        _validate_split_indices(splits, class_indices.size)
        return splits

    rng = np.random.default_rng(seed)
    split_parts = {name: [] for name in ("train", "val", "test")}
    for class_index in range(class_values.size):
        class_members = np.flatnonzero(class_indices == class_index)
        if class_members.size < 3:
            raise ValueError("Every class needs at least three examples to split")
        shuffled = rng.permutation(class_members)
        train_count = int(round(class_members.size * train_fraction))
        val_count = int(round(class_members.size * val_fraction))
        if min(train_count, val_count, class_members.size - train_count - val_count) < 1:
            raise ValueError("Every class must contribute samples to all three splits")
        split_parts["train"].append(shuffled[:train_count])
        split_parts["val"].append(shuffled[train_count : train_count + val_count])
        split_parts["test"].append(shuffled[train_count + val_count :])

    splits = {
        name: np.concatenate(parts).astype(np.int64, copy=False)
        for name, parts in split_parts.items()
    }
    for indices in splits.values():
        rng.shuffle(indices)
    _validate_split_indices(splits, class_indices.size)

    split_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=split_path.parent, prefix=f"{split_path.name}.", suffix=".tmp", delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            np.savez(
                temporary_file,
                train=splits["train"],
                val=splits["val"],
                test=splits["test"],
                metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
            )
        os.replace(temporary_path, split_path)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    return splits


class Shapes3DDataset(Dataset):
    """Read 64x64 RGB images on demand from an HDF5 file."""

    def __init__(
        self,
        h5_path: str | Path,
        indices: np.ndarray,
        class_indices: np.ndarray | None = None,
        transform=None,
        return_labels: bool = True,
    ) -> None:
        if return_labels and class_indices is None:
            raise ValueError("class_indices are required when return_labels is True")
        self.h5_path = str(h5_path)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.class_indices = (
            np.asarray(class_indices, dtype=np.int64)
            if class_indices is not None
            else None
        )
        self.transform = transform
        self.return_labels = return_labels
        self._h5_file = None
        self._h5_pid = None

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_h5_file"] = None
        state["_h5_pid"] = None
        return state

    def _get_h5_file(self):
        process_id = os.getpid()
        if self._h5_file is None or self._h5_pid != process_id:
            self._h5_file = h5py.File(self.h5_path, "r")
            self._h5_pid = process_id
        return self._h5_file

    def __getitem__(self, item: int) -> torch.Tensor | tuple[torch.Tensor, int]:
        sample_index = int(self.indices[item])
        image = np.asarray(self._get_h5_file()["images"][sample_index])
        image_tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float().div_(255.0)
        if self.transform is not None:
            image_tensor = self.transform(image_tensor)
        if not self.return_labels:
            return image_tensor
        return image_tensor, int(self.class_indices[sample_index])


class InMemoryShapes3DDataset(Dataset):
    """Index a shared CPU uint8 image tensor without accessing HDF5 per sample."""

    def __init__(
        self,
        images: torch.Tensor,
        indices: np.ndarray,
        class_indices: np.ndarray,
    ) -> None:
        if images.dtype != torch.uint8 or images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError("images must be a uint8 tensor with shape (N, H, W, 3)")
        self.images = images
        self.indices = np.asarray(indices, dtype=np.int64)
        self.class_indices = np.asarray(class_indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample_index = int(self.indices[item])
        image = self.images[sample_index].permute(2, 0, 1)
        # A scalar, or one class per factor when class_indices is (N, factors).
        return image, torch.tensor(self.class_indices[sample_index])