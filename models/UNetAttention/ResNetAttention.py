import torch

class ResNetAttention(torch.nn.Module):
  def __init__(self, channels, reduction=16):
    super().__init__()

    assert channels // reduction > 0

    # B, C, W*H
    # B, 1, W*H
    self.spatial_attention = torch.nn.Sequential(
        torch.nn.Conv1d(channels, 1, kernel_size=1),
        torch.nn.Softmax(dim=-1),
    )

    # B, C, 1, 1
    # B, C / r, 1, 1
    # B, C / r, 1, 1
    # B, C, 1, 1
    self.mlp = torch.nn.Sequential(
        torch.nn.Conv2d(in_channels=channels, out_channels=channels // reduction, kernel_size=1),
        torch.nn.ReLU(),
        torch.nn.Conv2d(in_channels=channels // reduction, out_channels=channels, kernel_size=1),
        torch.nn.Sigmoid()
    )

  def forward(self, x):
    B, C, H, W = x.shape

    x_flattened = x.reshape(B, C, H * W)
    x_spatial = self.spatial_attention(x_flattened)

    x_summed = torch.sum(x_spatial * x_flattened, dim=-1, keepdim=True)
    x_summed = x_summed.view(B, C, 1, 1)

    x_mlp = self.mlp(x_summed)

    return x_mlp * x


if __name__ == "__main__":
    print(ResNetAttention(64)(torch.randn(64, 64, 256, 256)).shape)