import torch
import models.UNet.Convolution as Convolution

class TripleConvolution(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.layer = torch.nn.Sequential(
            Convolution.Convolution(in_channels, out_channels),
            Convolution.Convolution(out_channels, out_channels),
            Convolution.Convolution(out_channels, out_channels),
        )

    def forward(self, x):
        return self.layer(x)
