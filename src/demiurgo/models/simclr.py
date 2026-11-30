"""SimCLR: ResNet-18 backbone, MLP projection head and NT-Xent loss."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from demiurgo.models.resnet import get_resnet18


class SimCLR(nn.Module):
    """``encoder`` yields the representation h; ``projector`` maps it to z.

    The loss is computed on z. After training, the projector is discarded and
    h is the representation to analyze.
    """

    def __init__(
        self,
        projection_hidden_dim: int = 512,
        projection_dim: int = 128,
        small_input: bool = False,
    ) -> None:
        super().__init__()
        # The default stem matches the supervised 3D Shapes ResNet-18.
        self.encoder = get_resnet18(
            num_classes=1, pretrained=False, small_input=small_input
        )
        self.feature_dim = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()
        self.projector = nn.Sequential(
            nn.Linear(self.feature_dim, projection_hidden_dim, bias=False),
            nn.BatchNorm1d(projection_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(projection_hidden_dim, projection_dim),
        )

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(images)
        return features, self.projector(features)


def nt_xent_loss(
    first: torch.Tensor, second: torch.Tensor, temperature: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """NT-Xent loss and contrastive top-1 accuracy.

    ``first[i]`` and ``second[i]`` are the projections of two views of image i.
    Every other view in the batch acts as a negative.
    """
    if first.ndim != 2 or first.shape != second.shape:
        raise ValueError("Both projections must have the same shape (B, D)")
    batch_size = first.size(0)
    if batch_size < 2:
        raise ValueError("NT-Xent needs at least two images to have negatives")
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    # float32 keeps the similarities stable under mixed precision.
    projections = F.normalize(torch.cat([first, second]).float(), dim=1)
    logits = projections @ projections.T / temperature
    # A view must not be compared with itself.
    logits.fill_diagonal_(float("-inf"))
    targets = torch.arange(2 * batch_size, device=logits.device).roll(batch_size)
    loss = F.cross_entropy(logits, targets)
    accuracy = (logits.argmax(dim=1) == targets).float().mean()
    return loss, accuracy
