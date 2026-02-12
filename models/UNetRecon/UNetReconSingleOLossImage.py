import torch
import torchvision
import matplotlib.pyplot as plt
import torch.utils.checkpoint as checkpoint
from PIL import Image

import numpy as np
import cv2
import skimage.morphology as sk
import math

from models.UNet.UNet import *


def circle_ise(input_img):
    # In : (N, H, W)
    # Out : (N, H, W)
    # Max value allowed : 128
    output_img = np.zeros(input_img.shape)
    non_null_coords = np.column_stack((np.where(input_img >= 0.8)))

    for coord in non_null_coords:
        radius_val = int(input_img[*coord])

        if radius_val != 0:
            cv2.circle(
                output_img[coord[0]],
                coord[1:][::-1],
                radius_val,
                color=1.0,
                thickness=-1  # outline only
            )

    return output_img


class UNetReconSingleOLossImage(torch.nn.Module):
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
        d1_res = self.d1(x)  # (B, 64, 256, 256)     1
        d2_res = self.d2(d1_res)  # (B, 128, 128, 128)    2
        d3_res = self.d3(d2_res)  # (B, 256, 64, 64)      3
        d4_res = self.d4(d3_res)  # (B, 512, 32, 32)      4
        d5_res = self.d5(d4_res)  # (B, 1024, 16, 16)     -

        u1_res = self.u1(d5_res, d4_res)
        u2_res = self.u2(u1_res, d3_res)
        u3_res = self.u3(u2_res, d2_res)
        u4_res = self.u4(u3_res, d1_res)

        return self.output(u4_res)

    def CalculateLossAndStep(self, x, y, model, opt):
        # (N, 1, H, W)
        y_hat = model(x)

        """
        loss_bce   = torch.nn.MSELoss(reduction='mean')
        loss_image = loss_bce(y_hat, y)

        loss_image.backward()
        opt.step()
        """

        pred = torch.sigmoid(y_hat)

        weight = 1 + 0 * y  # torch tensor, no numpy

        loss = (weight * (y_hat - y) ** 2).mean()

        loss.backward()
        opt.step()

        return y_hat, loss.item()

    def CalculateLoss(self, x, y, model):
        # (N, 1, H, W)
        y_hat = model(x)

        """
        loss_bce   = torch.nn.MSELoss(reduction='mean')
        loss_image = loss_bce(y_hat, y)
        """

        pred = torch.sigmoid(y_hat)

        weight = 1 + 0 * y  # torch tensor, no numpy

        loss = (weight * (y_hat - y) ** 2).mean()

        return y_hat, loss.item()

    def OutputImages(self, x: torch.Tensor, grouped_plot: bool = True, save_path: str = None, prediction: bool = False, starting_i = 0, dilate=False):
        y_hat = self(x).detach().squeeze(1).cpu()

        if prediction:
            y_hat = (y_hat > 0.95)

            y_hat = y_hat.numpy()

            if dilate:
                footprint = np.array([[True, True, True], [True, False, True], [True, True, True]])

                dilated_y_hat = np.zeros_like(y_hat)

                for i in range(y_hat.shape[0]):
                    dilated_y_hat[i] = sk.dilation(y_hat[i], footprint=footprint)

                y_hat[dilated_y_hat != y_hat] = 0

        else:
            y_hat = torch.sigmoid(y_hat)
            y_hat = y_hat.numpy()

        for i in range(x.shape[0]):
            if save_path is None:
                plt.title("256x256 Output")
                plt.imshow(y_hat[i], cmap="grey", vmin=0, vmax=1)
                plt.show()

                plt.close()

            if save_path is not None:
                im = Image.fromarray((y_hat[i] * 255).astype(np.uint8))
                im.save(f"{save_path}_{i + starting_i}.png")

    def OutputReconstruction(self, x: torch.Tensor, grouped_plot: bool = True, save_path: str = None, prediction: bool = False, starting_i = 0, dilate=False):
        y_hat = self(x).detach().squeeze(1).cpu().numpy()

        """
        masked_reconstructed_img_pred = np.logical_and(recon_img, recon_img > 0.5)
        masked_reconstructed_img_pred = (masked_reconstructed_img_pred - 0.5) * 2

        masked_reconstructed_img_pred = torch.Tensor(circle_ise(masked_reconstructed_img_pred))
        """

        if dilate:
            footprint = np.array([[True, True, True], [True, False, True], [True, True, True]])


            dilated_y_hat = y_hat.copy()
            dilated_y_hat = (dilated_y_hat > 0.95)

            for i in range(y_hat.shape[0]):
                dilated_y_hat[i] = sk.dilation(dilated_y_hat[i], footprint=footprint)

            dilated_y_hat[dilated_y_hat != (y_hat > 0.95)] = 0

            y_hat[dilated_y_hat == 0] = 0


        masked_reconstructed_img_pred = circle_ise(y_hat)

        for i in range(x.shape[0]):
            if save_path is None:
                plt.title("256x256 Output")
                plt.imshow(masked_reconstructed_img_pred[i], cmap="grey", vmin=0, vmax=1)
                plt.show()

                plt.close()

            if save_path is not None:
                im = Image.fromarray((masked_reconstructed_img_pred[i] * 255).astype(np.uint8))
                im.save(f"{save_path}_{i + starting_i}.png")
