import torch

class OutputConvolution(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.layer = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x):
        return self.layer(x)
