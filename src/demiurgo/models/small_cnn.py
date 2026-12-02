"""Small CNN for 32x32 3D Shapes, cheap enough to train several on a CPU.

Every stage is addressable by name so that a model can be cut after a stage
(``features``) and resumed from it (``resume``): that is what model stitching
needs.
"""

import torch
import torch.nn as nn

from demiurgo.data.shapes3d import FACTOR_COLUMNS

# Number of values of each factor, in FACTOR_COLUMNS order.
FACTOR_SIZES = {
    "floor_hue": 10,
    "wall_hue": 10,
    "object_hue": 10,
    "scale": 8,
    "shape": 4,
    "orientation": 15,
}
STAGES = ("block1", "block2", "block3", "block4", "embedding")


def _block(c_in: int, c_out: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    """32x32 -> 32x32x32 -> 16x16x64 -> 8x8x128 -> 4x4x128 -> 128 -> heads."""

    def __init__(self, factors: tuple[str, ...], width: int = 32) -> None:
        super().__init__()
        unknown = set(factors) - set(FACTOR_COLUMNS)
        if unknown:
            raise ValueError(f"Unknown factors: {sorted(unknown)}")
        self.factors = tuple(factors)
        w = width
        self.block1 = _block(3, w, 1)
        self.block2 = _block(w, 2 * w, 2)
        self.block3 = _block(2 * w, 4 * w, 2)
        self.block4 = _block(4 * w, 4 * w, 2)
        self.embedding = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(4 * w, 4 * w),
            nn.ReLU(inplace=True),
        )
        self.heads = nn.ModuleDict(
            {f: nn.Linear(4 * w, FACTOR_SIZES[f]) for f in self.factors}
        )

    def features(self, x: torch.Tensor, stage: str) -> torch.Tensor:
        """Activations after ``stage``."""
        for name in STAGES:
            x = getattr(self, name)(x)
            if name == stage:
                return x
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")

    def resume(self, h: torch.Tensor, stage: str) -> dict[str, torch.Tensor]:
        """Run from the activations after ``stage`` to the logits of every head."""
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
        for name in STAGES[STAGES.index(stage) + 1 :]:
            h = getattr(self, name)(h)
        return {f: head(h) for f, head in self.heads.items()}

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.resume(self.features(x, "embedding"), "embedding")
