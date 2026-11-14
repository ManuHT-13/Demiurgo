"""Download the official 3D Shapes HDF5 file without overwriting existing data."""

import argparse
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen


DATASET_URL = "https://storage.googleapis.com/3d-shapes/3dshapes.h5"
HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"


def download_dataset(destination: Path) -> None:
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing dataset: {destination}"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, prefix="3dshapes_", suffix=".download", delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            with urlopen(DATASET_URL, timeout=60) as response:
                while chunk := response.read(8 * 1024 * 1024):
                    temporary_file.write(chunk)

        with temporary_path.open("rb") as downloaded_file:
            if downloaded_file.read(len(HDF5_SIGNATURE)) != HDF5_SIGNATURE:
                raise ValueError("Downloaded file does not have a valid HDF5 signature")

        if destination.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing dataset: {destination}"
            )
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    print(f"Downloaded official 3D Shapes dataset to {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/3dshapes.h5"),
        help="Destination path (existing files are never overwritten)",
    )
    args = parser.parse_args()
    download_dataset(args.output)


if __name__ == "__main__":
    main()