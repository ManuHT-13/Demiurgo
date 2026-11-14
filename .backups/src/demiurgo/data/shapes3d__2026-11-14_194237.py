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
    h5_path: str | Path, max_available_fraction: float = 0.6
) -> torch.Tensor:
    """Read all HDF5 images sequentially into a CPU uint8 tensor."""
    if not 0 < max_available_fraction <= 1:
        raise ValueError("max_available_fraction must be in (0, 1]")

    with h5py.File(h5_path, "r") as h5_file:
        if "images" not in h5_file:
            raise ValueError("Expected an HDF5 dataset named 'images'")
        image_dataset = h5_file["images"]
        if image_dataset.dtype != np.dtype("uint8"):
            raise ValueError(f"Expected uint8 images, got {image_dataset.dtype}")
        required_bytes = int(np.prod(image_dataset.shape, dtype=np.int64))
        available_bytes = available_ram_bytes()
        if required_bytes > available_bytes * max_available_fraction:
            raise MemoryError(
                f"Images require {required_bytes / 1024**3:.2f} GiB, but only "
                f"{available_bytes / 1024**3:.2f} GiB RAM is available; "
                f"the configured limit is {max_available_fraction:.0%} of available RAM"
            )
        image_array = image_dataset[:]

    return torch.from_numpy(image_array)


def encode_factor_values(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map sorted unique factor values to contiguous class indices."""
    if not np.isfinite(values).all():
        raise ValueError("Factor labels contain non-finite values")
    class_values = np.unique(values)
    if class_values.size < 2:
        raise ValueError("Classification requires at least two factor values")
    return class_values, np.searchsorted(class_values, values).astype(np.int64)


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
        class_indices: np.ndarray,
        transform=None,
    ) -> None:
        self.h5_path = str(h5_path)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.class_indices = np.asarray(class_indices, dtype=np.int64)
        self.transform = transform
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

    def __getitem__(self, item: int) -> tuple[torch.Tensor, int]:
        sample_index = int(self.indices[item])
        image = np.asarray(self._get_h5_file()["images"][sample_index])
        image_tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float().div_(255.0)
        if self.transform is not None:
            image_tensor = self.transform(image_tensor)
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

    def __getitem__(self, item: int) -> tuple[torch.Tensor, int]:
        sample_index = int(self.indices[item])
        image = self.images[sample_index].permute(2, 0, 1)
        return image, int(self.class_indices[sample_index])