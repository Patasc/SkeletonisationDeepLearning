import torch
import torchvision
import torch.utils.checkpoint as checkpoint
import matplotlib.pyplot as plt
import numpy as np

from PIL import Image

import models.UNetAttention.UNetResLayer as UNetResLayer
import models.UNetAttention.UNetResContextLayer as UNetResContextLayer


class Down(torch.nn.Module):
    def __init__(self, in_channels, out_channels, layer_func):
        super().__init__()
        self.layer = torch.nn.Sequential(
            torch.nn.MaxPool2d(2),
            layer_func(in_channels, out_channels),
        )

    def forward(self, x):
        return checkpoint.checkpoint(self.layer, x, use_reentrant=False)


class Up(torch.nn.Module):
    def __init__(self, in_channels, out_channels, layer_func):
        super().__init__()

        self.upsample = torch.nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.layer = layer_func(in_channels, out_channels)

    def forward(self, x, passthrough):
        x_up = self.upsample(x)

        x_cat = torch.cat([x_up, passthrough], dim=1)

        return checkpoint.checkpoint(self.layer, x_cat, use_reentrant=False)


class UNetAttention(torch.nn.Module):
    def __init__(self, n_channels, n_classes):
        super().__init__()

        self.d1 = UNetResLayer.UNetResLayer(n_channels, 64)
        self.d2 = Down(64, 128, UNetResLayer.UNetResLayer)
        self.d3 = Down(128, 256, UNetResContextLayer.UNetResContextLayer)
        self.d4 = Down(256, 512, UNetResContextLayer.UNetResContextLayer)
        self.d5 = Down(512, 1024, UNetResContextLayer.UNetResContextLayer)

        self.u1 = Up(1024, 512, UNetResContextLayer.UNetResContextLayer)
        self.u2 = Up(512, 256, UNetResContextLayer.UNetResContextLayer)
        self.u3 = Up(256, 128, UNetResLayer.UNetResLayer)
        self.u4 = Up(128, 64, UNetResLayer.UNetResLayer)

        self.o1 = torch.nn.Conv2d(512, n_classes, kernel_size=1)
        self.o2 = torch.nn.Conv2d(256, n_classes, kernel_size=1)
        self.o3 = torch.nn.Conv2d(128, n_classes, kernel_size=1)
        self.o4 = torch.nn.Conv2d(64, n_classes, kernel_size=1)

    def forward(self, x):
        # (B, C, W, H)
        d1_res = self.d1(x)  # (B, 64, 256, 256)     1
        d2_res = self.d2(d1_res)  # (B, 128, 128, 128)    2
        d3_res = self.d3(d2_res)  # (B, 256, 64, 64)      3
        d4_res = self.d4(d3_res)  # (B, 512, 32, 32)      4
        d5_res = self.d5(d4_res)  # (B, 1024, 16, 16)     -

        u1_res = self.u1(d5_res, d4_res)
        u2_res = self.u2(u1_res, d3_res)
        u3_res = self.u3(u2_res, d2_res)
        u4_res = self.u4(u3_res, d1_res)

        o1_res = self.o1(u1_res)
        o2_res = self.o2(u2_res)
        o3_res = self.o3(u3_res)
        o4_res = self.o4(u4_res)

        return o1_res, o2_res, o3_res, o4_res


    def CalculateLossAndStep(self, x, y, model, opt):
        y_hat_1, y_hat_2, y_hat_3, y_hat_4 = model(x)

        y_3 = torchvision.transforms.Resize((128, 128))(y)
        y_2 = torchvision.transforms.Resize((64, 64))(y)
        y_1 = torchvision.transforms.Resize((32, 32))(y)

        loss_score = 0

        loss_score += torchvision.ops.focal_loss.sigmoid_focal_loss(y_hat_1, y_1, alpha=0.9, gamma=1.0, reduction="mean").item()
        loss_score += torchvision.ops.focal_loss.sigmoid_focal_loss(y_hat_2, y_2, alpha=0.9, gamma=1.0, reduction="mean").item()
        loss_score += torchvision.ops.focal_loss.sigmoid_focal_loss(y_hat_3, y_3, alpha=0.9, gamma=1.0, reduction="mean").item()

        loss = torchvision.ops.focal_loss.sigmoid_focal_loss(y_hat_4, y, alpha=0.9, gamma=1.0, reduction="mean")
        loss_score += loss.item()

        loss.backward()
        opt.step()

        return y_hat_4, loss_score

    def CalculateLoss(self, x, y, model):
        _, _, _, y_hat_4 = model(x)
        loss_score = torchvision.ops.focal_loss.sigmoid_focal_loss(y_hat_4, y, alpha=0.9, gamma=1.0, reduction="mean").item()

        return y_hat_4, loss_score


    def OutputImages(self, x: torch.Tensor, grouped_plot: bool = True, save_path: str = None, prediction: bool = False, starting_i = 0):
        y_hat_1, y_hat_2, y_hat_3, y_hat_4 = (i.detach().squeeze(1) for i in self(x))

        y_hat_1 = torch.sigmoid(y_hat_1)
        y_hat_2 = torch.sigmoid(y_hat_2)
        y_hat_3 = torch.sigmoid(y_hat_3)
        y_hat_4 = torch.sigmoid(y_hat_4)

        if prediction:
            y_hat_1 = (y_hat_1 > 0.5)
            y_hat_2 = (y_hat_2 > 0.5)
            y_hat_3 = (y_hat_3 > 0.5)
            y_hat_4 = (y_hat_4 > 0.5)

        y_hat_1 = y_hat_1.cpu().numpy()
        y_hat_2 = y_hat_2.cpu().numpy()
        y_hat_3 = y_hat_3.cpu().numpy()
        y_hat_4 = y_hat_4.cpu().numpy()

        for i in range(x.shape[0]):
            if save_path is None:
                if grouped_plot:
                    fig, ax = plt.subplots(2, 2, constrained_layout=True)

                    ax[0, 0].set_title("32x32   Output")
                    ax[0, 1].set_title("64x64   Output")
                    ax[1, 0].set_title("128x128 Output")
                    ax[1, 1].set_title("256x256 Output")

                    ax[0, 0].imshow(y_hat_1[i])
                    ax[0, 1].imshow(y_hat_2[i])
                    ax[1, 0].imshow(y_hat_3[i])
                    ax[1, 1].imshow(y_hat_4[i])

                else:
                    # TODO: Not worth hopefully
                    pass

                plt.show()
                plt.close()
            else:
                im = Image.fromarray((y_hat_1[i] * 255).astype(np.uint8))
                im.save(f"{save_path}_{i + starting_i}_1.png")

                im = Image.fromarray((y_hat_2[i] * 255).astype(np.uint8))
                im.save(f"{save_path}_{i + starting_i}_2.png")

                im = Image.fromarray((y_hat_3[i] * 255).astype(np.uint8))
                im.save(f"{save_path}_{i + starting_i}_3.png")

                im = Image.fromarray((y_hat_4[i] * 255).astype(np.uint8))
                im.save(f"{save_path}_{i + starting_i}_4.png")
