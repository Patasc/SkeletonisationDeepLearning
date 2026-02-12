import torch

import models.UNetAttention.ResNetBlock as ResNetBlock

class UNetResLayer(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.layer = torch.nn.Sequential(
            ResNetBlock.ResNetBlock(in_channels, out_channels),
            ResNetBlock.ResNetBlock(out_channels, out_channels),
            ResNetBlock.ResNetBlock(out_channels, out_channels),
        )

    def forward(self, x):
        return self.layer(x)
