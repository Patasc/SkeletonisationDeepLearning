import torch
import torchvision
import matplotlib.pyplot as plt
import torch.utils.checkpoint as checkpoint
from PIL import Image
import numpy as np

import models.UNet.TripleConvolution as TripleConvolution
import models.UNet.OutputConvolution as OutputConvolution


class Down(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layer = torch.nn.Sequential(
            torch.nn.MaxPool2d(2),
            TripleConvolution.TripleConvolution(in_channels, out_channels),
        )

    def forward(self, x):
        return checkpoint.checkpoint(self.layer, x, use_reentrant=False)


class Up(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.upsample = torch.nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.layer = TripleConvolution.TripleConvolution(in_channels, out_channels)

    def forward(self, x, passthrough):
        x_up = self.upsample(x)

        x_cat = torch.cat([x_up, passthrough], dim=1)

        return checkpoint.checkpoint(self.layer, x_cat, use_reentrant=False)


class UNet(torch.nn.Module):
    def __init__(self, n_channels, n_classes):
        super().__init__()

        self.d1 = TripleConvolution.TripleConvolution(n_channels, 64)
        self.d2 = Down(64, 128)
        self.d3 = Down(128, 256)
        self.d4 = Down(256, 512)
        self.d5 = Down(512, 1024)

        self.u1 = Up(1024, 512)
        self.u2 = Up(512, 256)
        self.u3 = Up(256, 128)
        self.u4 = Up(128, 64)

        self.output = OutputConvolution.OutputConvolution(64, n_classes)


    def forward(self, x):
                                            # (B, C, W, H)
        d1_res = self.d1(x)                 # (B, 64, 256, 256)     1
        d2_res = self.d2(d1_res)            # (B, 128, 128, 128)    2
        d3_res = self.d3(d2_res)            # (B, 256, 64, 64)      3
        d4_res = self.d4(d3_res)            # (B, 512, 32, 32)      4
        d5_res = self.d5(d4_res)            # (B, 1024, 16, 16)     -


        u1_res = self.u1(d5_res, d4_res)
        u2_res = self.u2(u1_res, d3_res)
        u3_res = self.u3(u2_res, d2_res)
        u4_res = self.u4(u3_res, d1_res)

        return self.output(u4_res)


    def CalculateLossAndStep(self, x, y, model, opt):
        y_hat = model(x)

        loss = torchvision.ops.focal_loss.sigmoid_focal_loss(y_hat, y, alpha=0.99, gamma=2.0, reduction='mean')

        loss.backward()
        opt.step()

        return y_hat, loss.item()

    def CalculateLoss(self, x, y, model):
        y_hat = model(x)

        return y_hat, torchvision.ops.focal_loss.sigmoid_focal_loss(y_hat, y, alpha=0.99, gamma=2.0, reduction='mean').item()

    def OutputImages(self, x: torch.Tensor, grouped_plot: bool = True, save_path: str = None, prediction: bool = False, starting_i = 0):
        y_hat = torch.sigmoid(self(x).detach().squeeze(1))

        if prediction:
            y_hat = (y_hat > 0.5)

        y_hat = y_hat.cpu().numpy()

        for i in range(x.shape[0]):
            if save_path is None:
                plt.title("256x256 Output")
                plt.imshow(y_hat[i])

                plt.show()
            else:
                im = Image.fromarray((y_hat[i] * 255).astype(np.uint8))
                im.save(f"{save_path}_{i + starting_i}.png")

            plt.close()
