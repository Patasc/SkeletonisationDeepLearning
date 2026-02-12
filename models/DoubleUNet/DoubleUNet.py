import torch
import torchvision

import models.UNet.UNet as UNet

class DoubleUNet(torch.nn.Module):
    def __init__(self, n_channels, n_classes):
        super().__init__()

        self.layer = torch.nn.Sequential(
            UNet.UNet(n_channels, 1),
            UNet.UNet(1, n_classes)
        )

    def forward(self, x):
        return self.layer(x)

    def CalculateLossAndStep(self, x, y, model, opt):
        y_hat = model(x)

        # sum vs mean vs none
        loss = torchvision.ops.focal_loss.sigmoid_focal_loss(y_hat, y, alpha=0.9, gamma=1.0, reduction='sum')

        loss.backward()
        opt.step()

        return y_hat, loss.item()

    def CalculateLoss(self, x, y, model):
        y_hat = model(x)

        return y_hat, torchvision.ops.focal_loss.sigmoid_focal_loss(y_hat, y, alpha=0.9, gamma=1.0, reduction='mean').item()