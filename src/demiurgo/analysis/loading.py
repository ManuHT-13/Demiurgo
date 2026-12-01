"""Load a frozen encoder and the decoder trained on it."""

from dataclasses import dataclass
from pathlib import Path

import torch

from demiurgo.models.conv_decoder import ConvDecoder64
from demiurgo.models.resnet_encoder import TruncatedResNetEncoder, load_backbone


@dataclass
class ModelPair:
    encoder: torch.nn.Module
    decoder: torch.nn.Module
    mean: torch.Tensor
    std: torch.Tensor
    regime: str = ""
    split_path: str = ""
    checkpoints: tuple[Path, ...] = ()

    @property
    def device(self) -> torch.device:
        return self.mean.device

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Images in [0, 1] to embeddings."""
        return self.encoder((images - self.mean) / self.std)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)


def load_pair(decoder_checkpoint: str | Path, device: str = "cpu") -> ModelPair:
    """Load a ``train_decoder.py`` checkpoint and its encoder."""
    decoder_checkpoint = Path(decoder_checkpoint)
    saved = torch.load(decoder_checkpoint, map_location="cpu", weights_only=True)
    encoder_checkpoint = Path(saved["encoder_checkpoint"])
    encoder_saved = torch.load(encoder_checkpoint, map_location="cpu", weights_only=True)

    backbone, regime = load_backbone(encoder_saved)
    encoder = TruncatedResNetEncoder(backbone, saved["encoder_layer"])
    decoder = ConvDecoder64(saved["latent_dim"])
    decoder.load_state_dict(saved["model_state_dict"])
    for model in (encoder, decoder):
        model.to(device).eval().requires_grad_(False)

    normalization = saved["normalization"]
    return ModelPair(
        encoder=encoder,
        decoder=decoder,
        mean=torch.tensor(normalization["mean"], device=device).view(1, 3, 1, 1),
        std=torch.tensor(normalization["std"], device=device).view(1, 3, 1, 1),
        regime=regime,
        split_path=encoder_saved["split_path"],
        checkpoints=(decoder_checkpoint, encoder_checkpoint),
    )


def load_classifier(pair: ModelPair) -> torch.nn.Linear | None:
    """The classification head of a supervised encoder, or None for SimCLR."""
    saved = torch.load(pair.checkpoints[1], map_location="cpu", weights_only=True)
    state = saved.get("model_state_dict", {})
    if "encoder_state_dict" in saved or "fc.weight" not in state:
        return None
    n_classes, n_features = state["fc.weight"].shape
    head = torch.nn.Linear(n_features, n_classes)
    head.load_state_dict({"weight": state["fc.weight"], "bias": state["fc.bias"]})
    return head.to(pair.device).eval().requires_grad_(False)


@torch.no_grad()
def embed(pair: ModelPair, images: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    """Embed uint8 images (N, H, W, 3). Returns a CPU tensor (N, d)."""
    embeddings = []
    for batch in images.split(batch_size):
        batch = batch.to(pair.device).permute(0, 3, 1, 2).float() / 255
        embeddings.append(pair.encode(batch).cpu())
    return torch.cat(embeddings)
