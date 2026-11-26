import torch
import torch.nn.functional as F

from demiurgo.models.conv_autoencoder import ConvAutoencoder64


def test_conv_autoencoder_shape_mse_and_gradients():
    model = ConvAutoencoder64(latent_dim=64)
    images = torch.rand(2, 3, 64, 64)

    latents = model.encode(images)
    reconstructions = model(images)
    loss = F.mse_loss(reconstructions, images)

    assert latents.shape == (2, 64)
    assert reconstructions.shape == images.shape
    assert torch.isfinite(loss)
    assert reconstructions.min() >= 0
    assert reconstructions.max() <= 1

    loss.backward()
    encoder_has_gradient = any(
        parameter.grad is not None and parameter.grad.abs().sum() > 0
        for parameter in model.encoder_convs.parameters()
    ) or any(
        parameter.grad is not None and parameter.grad.abs().sum() > 0
        for parameter in model.to_latent.parameters()
    )
    decoder_has_gradient = any(
        parameter.grad is not None and parameter.grad.abs().sum() > 0
        for parameter in model.from_latent.parameters()
    ) or any(
        parameter.grad is not None and parameter.grad.abs().sum() > 0
        for parameter in model.decoder_convs.parameters()
    )
    assert encoder_has_gradient
    assert decoder_has_gradient