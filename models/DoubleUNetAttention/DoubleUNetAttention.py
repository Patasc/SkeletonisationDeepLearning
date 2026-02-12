import torch
import torchvision

import models.UNet.UNet as UNet
import models.UNetAttention.UNetAttention as UNetAttention

# Oop 80GB+ RAM, no go
class DoubleUNetAttention(torch.nn.Module):
    def __init__(self, n_channels, n_classes):
        super().__init__()

        self.layer_1 = UNet.UNet(n_channels, n_classes)
        self.layer_2 = UNetAttention.UNetAttention(n_classes, n_classes)

    def forward(self, x):
        l1_res = self.layer_1(x)
        return self.layer_2(l1_res)

    def CalculateLossAndStep(self, x, y, model, opt):
        y_hat_1, y_hat_2, y_hat_3, y_hat_4 = model(x)

        y_3 = torchvision.transforms.Resize((128, 128))(y)
        y_2 = torchvision.transforms.Resize((64, 64))(y)
        y_1 = torchvision.transforms.Resize((32, 32))(y)

        loss_score = 0

        loss_score += torchvision.ops.focal_loss.sigmoid_focal_loss(y_hat_1, y_1, alpha=0.9, gamma=1.0, reduction='mean').item()
        loss_score += torchvision.ops.focal_loss.sigmoid_focal_loss(y_hat_2, y_2, alpha=0.9, gamma=1.0, reduction='mean').item()
        loss_score += torchvision.ops.focal_loss.sigmoid_focal_loss(y_hat_3, y_3, alpha=0.9, gamma=1.0, reduction='mean').item()

        loss = torchvision.ops.focal_loss.sigmoid_focal_loss(y_hat_4, y, alpha=0.9, gamma=1.0, reduction='mean')
        loss_score += loss.item()

        loss.backward()
        opt.step()

        return y_hat_4, loss_score
