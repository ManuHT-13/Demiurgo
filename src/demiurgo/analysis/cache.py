"""Cache dictionaries of arrays on disk."""

import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np
import torch


def _fingerprint(value):
    """A JSON-friendly summary that changes whenever the content changes."""
    if isinstance(value, torch.Tensor):
        value = value.cpu().numpy()
    if isinstance(value, np.ndarray):
        digest = hashlib.sha256(value.tobytes()).hexdigest()
        return [str(value.dtype), list(value.shape), digest]
    if isinstance(value, Path):
        with value.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()
    if isinstance(value, dict):
        return {key: _fingerprint(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_fingerprint(item) for item in value]
    return value


def cached(
    cache_dir: str | Path, key_parts: dict, compute: Callable[[], dict]
) -> dict[str, np.ndarray]:
    """Return the saved result for ``key_parts``, or compute and save it.

    Paths in the key are hashed by content. The source of this package is part
    of the key, so changing the code discards old results.
    """
    code = sorted(Path(__file__).parent.glob("*.py"))
    key = json.dumps(_fingerprint({**key_parts, "code": code}), sort_keys=True)
    path = Path(cache_dir) / f"{hashlib.sha256(key.encode()).hexdigest()[:24]}.npz"

    if not path.is_file():
        result = {
            name: value.cpu().numpy() if isinstance(value, torch.Tensor) else value
            for name, value in compute().items()
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        # Writing to a temporary file avoids half-written cache entries.
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **result)
        temporary.replace(path)

    with np.load(path) as saved:
        return {name: saved[name] for name in saved.files}
