"""Use a trained ResNet-18 backbone, cut at a chosen point, as a frozen encoder."""

import torch
import torch.nn as nn

from demiurgo.models.resnet import get_resnet18


_STEM = ("conv1", "bn1", "relu", "maxpool")
# Backbone modules that run after the stem for each cut point.
_CUT_POINTS = {
    "layer1": ("layer1",),
    "layer2": ("layer1", "layer2"),
    "layer3": ("layer1", "layer2", "layer3"),
    # Each of the 256 channels of layer3 averaged over its spatial positions.
    "layer3_avg": ("layer1", "layer2", "layer3", "avgpool"),
    "layer4": ("layer1", "layer2", "layer3", "layer4"),
    "avgpool": ("layer1", "layer2", "layer3", "layer4", "avgpool"),
}
ENCODER_LAYERS = tuple(_CUT_POINTS)


class TruncatedResNetEncoder(nn.Module):
    """Run a ResNet-18 up to the cut point ``layer`` and flatten the output."""

    def __init__(self, backbone: nn.Module, layer: str) -> None:
        super().__init__()
        if layer not in _CUT_POINTS:
            raise ValueError(f"layer must be one of {ENCODER_LAYERS}, got {layer!r}")
        names = _STEM + _CUT_POINTS[layer]
        self.layers = nn.Sequential(*(getattr(backbone, name) for name in names))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.layers(images).flatten(start_dim=1)


def load_backbone(checkpoint: dict) -> tuple[nn.Module, str]:
    """Load the backbone from a supervised or SimCLR checkpoint.

    ``train_3dshapes.py`` (correct or random labels) stores the whole classifier
    in ``model_state_dict``. ``train_simclr.py`` stores the backbone without the
    projection head in ``encoder_state_dict``.
    """
    config = checkpoint["config"]
    if "encoder_state_dict" in checkpoint:
        regime = "simclr"
        state = checkpoint["encoder_state_dict"]
        small_input = bool(config["model"].get("small_input", False))
    else:
        label_mode = checkpoint.get("training_label_mode")
        if label_mode is None:
            raise ValueError(
                "Expected a checkpoint from train_3dshapes.py or train_simclr.py"
            )
        regime = f"supervised ({label_mode} labels)"
        # The classification head is not part of the backbone.
        state = {
            key: value
            for key, value in checkpoint["model_state_dict"].items()
            if not key.startswith("fc.")
        }
        small_input = False

    backbone = get_resnet18(num_classes=1, pretrained=False, small_input=small_input)
    backbone.fc = nn.Identity()
    backbone.load_state_dict(state)
    return backbone, regime


@torch.no_grad()
def encoder_output_dim(encoder: nn.Module, image_size: int = 64) -> int:
    """Size of the flattened features, measured with a dummy image."""
    was_training = encoder.training
    encoder.eval()
    output_dim = encoder(torch.zeros(1, 3, image_size, image_size)).shape[1]
    encoder.train(was_training)
    return output_dim
