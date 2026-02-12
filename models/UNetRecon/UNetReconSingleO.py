import torch
import torchvision
import matplotlib.pyplot as plt
import torch.utils.checkpoint as checkpoint

import numpy as np
import cv2
import math

from models.UNet.UNet import *

radius = [int(i / (2 * math.pi)) for i in range(129)]

def circle_ise(input_img):
    # In : (N, H, W)
    # Out : (N, H, W)
    # Max value allowed : 128
    output_img = np.zeros(input_img.shape)
    non_null_coords = np.column_stack((np.where(input_img > 0.05)))

    for coord in non_null_coords:
        radius_val = int(input_img[*coord] * 128)

        if radius_val != 0:
            cv2.circle(
                output_img[coord[0]],
                coord[1:][::-1],
                radius[radius_val],
                color=1.0,
                thickness=-1  # outline only
            )

    return output_img


class UNetReconSingleO(torch.nn.Module):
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

        recon_img = torch.sigmoid(y_hat.detach().cpu()).squeeze(1).numpy()

        masked_reconstructed_img_pred = np.logical_and(recon_img, recon_img > 0.5)
        masked_reconstructed_img_pred = (masked_reconstructed_img_pred - 0.5) * 2

        masked_reconstructed_img_pred = torch.Tensor(circle_ise(masked_reconstructed_img_pred))
        masked_reconstructed_img_pred = masked_reconstructed_img_pred.unsqueeze(1).cuda()

        loss_skeleton = torchvision.ops.focal_loss.sigmoid_focal_loss(y_hat, y, alpha=0.9, gamma=1.0, reduction='mean')

        loss_bce   = torch.nn.BCELoss(reduction='mean')
        loss_image = loss_bce(masked_reconstructed_img_pred, x)

        loss_skeleton_score = loss_skeleton.item()
        loss_image_score = loss_image.item()

        total_loss_score = loss_skeleton_score + loss_image_score

        w_skeleton = (total_loss_score - loss_skeleton_score) / total_loss_score
        w_image = (total_loss_score - loss_image_score) / total_loss_score


        loss = loss_skeleton * w_skeleton + loss_image * w_image

        loss.backward()
        opt.step()

        return y_hat, loss.item(), masked_reconstructed_img_pred

    def CalculateLoss(self, x, y, model):
        y_hat = model(x)

        recon_img = torch.sigmoid(y_hat.detach().cpu()).squeeze(1).numpy()

        masked_reconstructed_img_pred = np.logical_and(recon_img, recon_img > 0.5)
        masked_reconstructed_img_pred = (masked_reconstructed_img_pred - 0.5) * 2

        masked_reconstructed_img_pred = torch.Tensor(circle_ise(masked_reconstructed_img_pred))
        masked_reconstructed_img_pred = masked_reconstructed_img_pred.unsqueeze(1).cuda()

        loss_skeleton = torchvision.ops.focal_loss.sigmoid_focal_loss(y_hat, y, alpha=0.9, gamma=1.0, reduction='mean')

        loss_bce = torch.nn.BCELoss(reduction='mean')
        loss_image = loss_bce(masked_reconstructed_img_pred, x)

        loss_skeleton_score = loss_skeleton.item()
        loss_image_score = loss_image.item()

        total_loss_score = loss_skeleton_score + loss_image_score

        w_skeleton = (total_loss_score - loss_skeleton_score) / total_loss_score
        w_image = (total_loss_score - loss_image_score) / total_loss_score

        loss = loss_skeleton * w_skeleton + loss_image * w_image

        return y_hat, loss.item(), masked_reconstructed_img_pred

    def OutputImages(self, x: torch.Tensor, grouped_plot: bool = True, save_path: str = None, prediction: bool = False):
        y_hat = self(x).detach().squeeze(1)

        if prediction:
            y_hat = (torch.sigmoid(y_hat) > 0.5)

        y_hat = y_hat.numpy()

        for i in range(x.shape[0]):
            plt.title("256x256 Output")
            plt.imshow(y_hat[i])

            if save_path is None:
                plt.show()
            else:
                plt.savefig(f"{save_path}_{i}")

            plt.close()

    def OutputReconstruction(self, x: torch.Tensor, grouped_plot: bool = True, save_path: str = None, prediction: bool = False):
        y_hat = self(x).detach().squeeze(1)

        recon_img = torch.sigmoid(y_hat).numpy()

        masked_reconstructed_img_pred = np.logical_and(recon_img, recon_img > 0.5)
        masked_reconstructed_img_pred = (masked_reconstructed_img_pred - 0.5) * 2

        masked_reconstructed_img_pred = torch.Tensor(circle_ise(masked_reconstructed_img_pred))

        for i in range(x.shape[0]):
            plt.title("256x256 Output")
            plt.imshow(masked_reconstructed_img_pred[i], vmin=0, vmax=1)

            if save_path is None:
                plt.show()
            else:
                plt.savefig(f"{save_path}_{i}")

            plt.close()
