"""Batched augmentations with independent random parameters for every image.

Torchvision transforms applied to a batched tensor share one set of random
parameters across the batch, so these are implemented directly in PyTorch.
"""

import math

import torch
import torch.nn.functional as F


class SimCLRAugmentation:
    """Random resized crop, flip, color jitter and grayscale.

    Inputs and outputs are float tensors (B, 3, H, W) in [0, 1]. Setting a
    strength or probability to zero disables that augmentation. The color jitter
    runs in a fixed order, and the hue shift is a rotation in YIQ space, which
    approximates an HSV hue shift.
    """

    def __init__(
        self,
        crop_scale: tuple[float, float] = (0.5, 1.0),
        crop_ratio: tuple[float, float] = (0.75, 1.3333),
        horizontal_flip_probability: float = 0.5,
        color_jitter_probability: float = 0.8,
        brightness: float = 0.4,
        contrast: float = 0.4,
        saturation: float = 0.4,
        hue: float = 0.1,
        grayscale_probability: float = 0.2,
    ) -> None:
        if not 0 < crop_scale[0] <= crop_scale[1] <= 1:
            raise ValueError("crop_scale must satisfy 0 < min <= max <= 1")
        if not 0 < crop_ratio[0] <= crop_ratio[1]:
            raise ValueError("crop_ratio must satisfy 0 < min <= max")
        probabilities = (
            horizontal_flip_probability,
            color_jitter_probability,
            grayscale_probability,
        )
        if any(not 0 <= value <= 1 for value in probabilities):
            raise ValueError("Probabilities must be in [0, 1]")
        if any(not 0 <= value <= 1 for value in (brightness, contrast, saturation)):
            raise ValueError("brightness, contrast and saturation must be in [0, 1]")
        if not 0 <= hue <= 0.5:
            raise ValueError("hue must be in [0, 0.5]")
        self.crop_scale = tuple(crop_scale)
        self.crop_ratio = tuple(crop_ratio)
        self.horizontal_flip_probability = horizontal_flip_probability
        self.color_jitter_probability = color_jitter_probability
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue
        self.grayscale_probability = grayscale_probability

    def __call__(
        self, images: torch.Tensor, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        batch_size = images.size(0)

        def uniform(low: float, high: float) -> torch.Tensor:
            values = torch.rand(batch_size, device=images.device, generator=generator)
            return low + (high - low) * values

        def per_image(values: torch.Tensor) -> torch.Tensor:
            return values.view(-1, 1, 1, 1)

        images = self._crop_and_flip(images, uniform)

        apply_jitter = uniform(0, 1) < self.color_jitter_probability
        jittered = images
        factor = per_image(uniform(1 - self.brightness, 1 + self.brightness))
        jittered = (jittered * factor).clamp(0, 1)
        factor = per_image(uniform(1 - self.contrast, 1 + self.contrast))
        mean = _grayscale(jittered).mean(dim=(2, 3), keepdim=True)
        jittered = (mean + factor * (jittered - mean)).clamp(0, 1)
        factor = per_image(uniform(1 - self.saturation, 1 + self.saturation))
        gray = _grayscale(jittered)
        jittered = (gray + factor * (jittered - gray)).clamp(0, 1)
        if self.hue > 0:
            jittered = _shift_hue(jittered, uniform(-self.hue, self.hue))
        images = torch.where(per_image(apply_jitter), jittered, images)

        apply_gray = uniform(0, 1) < self.grayscale_probability
        return torch.where(
            per_image(apply_gray), _grayscale(images).expand_as(images), images
        )

    def _crop_and_flip(self, images: torch.Tensor, uniform) -> torch.Tensor:
        area = uniform(*self.crop_scale)
        ratio = uniform(*(math.log(value) for value in self.crop_ratio)).exp()
        width = (area * ratio).sqrt().clamp(max=1)
        height = (area / ratio).sqrt().clamp(max=1)
        # Offsets in [-1, 1] coordinates that keep the crop inside the image.
        shift_x = uniform(-1, 1) * (1 - width)
        shift_y = uniform(-1, 1) * (1 - height)
        flip = uniform(0, 1) < self.horizontal_flip_probability

        theta = torch.zeros((images.size(0), 2, 3), device=images.device)
        theta[:, 0, 0] = torch.where(flip, -width, width)
        theta[:, 0, 2] = shift_x
        theta[:, 1, 1] = height
        theta[:, 1, 2] = shift_y
        grid = F.affine_grid(theta, list(images.shape), align_corners=False)
        return F.grid_sample(
            images, grid, mode="bilinear", padding_mode="border", align_corners=False
        )


def _grayscale(images: torch.Tensor) -> torch.Tensor:
    weights = images.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    return (images * weights).sum(dim=1, keepdim=True)


def _shift_hue(images: torch.Tensor, turns: torch.Tensor) -> torch.Tensor:
    """Rotate each image's chroma by ``turns`` (1.0 is a full circle)."""
    to_yiq = images.new_tensor(
        [[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]]
    )
    angle = 2 * math.pi * turns
    rotation = images.new_zeros((images.size(0), 3, 3))
    rotation[:, 0, 0] = 1
    rotation[:, 1, 1] = angle.cos()
    rotation[:, 1, 2] = -angle.sin()
    rotation[:, 2, 1] = angle.sin()
    rotation[:, 2, 2] = angle.cos()
    transform = torch.linalg.inv(to_yiq) @ rotation @ to_yiq
    return torch.einsum("bij,bjhw->bihw", transform, images).clamp(0, 1)
