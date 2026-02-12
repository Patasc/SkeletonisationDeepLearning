import torch

class ResNetBlock(torch.nn.Module):
  def __init__(self, in_channels, out_channels):
    super().__init__()

    self.mlp = torch.nn.Sequential(
        torch.nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        torch.nn.BatchNorm2d(out_channels),
        torch.nn.ReLU(),
        torch.nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        torch.nn.BatchNorm2d(out_channels),
    )

    self.skip_path = torch.nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

    self.output_norm = torch.nn.ReLU()

  def forward(self, x):
    x_mlp = self.mlp(x)
    x_skip = self.skip_path(x)

    x_summed = x_mlp + x_skip

    return self.output_norm(x_summed)


if __name__ == "__main__":
    print(ResNetBlock(64)(torch.randn(64, 64, 256, 256)).shape)