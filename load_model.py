import torch
import numpy as np
from PIL import Image

import models.UNetAttention.UNetAttention as UNetAttention
import models.UNet.UNet as UNet
import models.UNetRecon.UNetReconSingleOLossImage as UNetReconSingleOLossImage

model = UNetReconSingleOLossImage.UNetReconSingleOLossImage(1, 1)
model.cuda()
model.load_state_dict(torch.load(f"model_weights/UnetReconSingleOLossImageThresholdBalancedWeights_500Epochs_early_stop.pth", map_location=torch.device('cuda')))
model.eval()


def get_datasets(in_dataset_filename="npy/in_pix.npy", out_dataset_filename="npy/out_pix.npy"):
    if in_dataset_filename[-3:] == "npz":
        data_in = np.load(in_dataset_filename)
        data_in = data_in[next(iter(data_in.keys()))] / 255
    else:
        data_in = np.load(in_dataset_filename) / 255    # Binary Image Shape    - Want [0, 1]
        # [B, H, W, 1]
        # TODO : Fix npz to be compressed & unsqueezed to match npy files
        data_in = np.squeeze(data_in, -1)

    if out_dataset_filename[-3:] == "npz":
        data_out = np.load(out_dataset_filename)
        data_out = data_out[next(iter(data_out.keys()))] / 255
    else:
        data_out = np.load(out_dataset_filename) / 255    # GT                  - Want [0, 1]
        # [B, H, W, 1]
        # TODO : Fix npz to be compressed & unsqueezed to match npy files
        data_out = np.squeeze(data_out, -1)

    return data_in, data_out



data_in, data_out = get_datasets()

"""
res = np.zeros((1, 256, 256))

for dataset in [train_dataset, val_dataset, test_dataset]:
    for x, y in dataset:
        x, y = x.cpu(), y.cpu()

        x = x.unsqueeze(1)  # (B, 1, H, W)
        y = y.unsqueeze(1)  # (B, 1, H, W)

        y_hat, _ = model.CalculateLoss(x, y, model)

        y_hat = y_hat.squeeze(1)

        res = np.concat((res, y_hat.cpu().detach().numpy()))

res = res[1:]

res = (res * 255).astype(np.uint8)
np.savez_compressed(f"npy/UNet_output/UNet_output", res)
"""

data_in = torch.Tensor(data_in).cuda()
data_in = data_in.unsqueeze(1)


batch_size = 64
splits = (900, 1000)

for i in range(0, data_in.shape[0], batch_size):
    model.OutputImages(data_in[i:i + batch_size], save_path=f"output_figures/UnetReconSingleOLossImageThresholdBalancedWeights_500Epochs_early_stop/output_img", starting_i = i)
    model.OutputImages(data_in[i:i + batch_size], save_path=f"output_figures/UnetReconSingleOLossImageThresholdBalancedWeights_500Epochs_early_stop_binarised/output_img", starting_i = i, prediction=True)
    model.OutputImages(data_in[i:i + batch_size], save_path=f"output_figures/UnetReconSingleOLossImageThresholdBalancedWeights_500Epochs_early_stop_binarised_dilated/output_img", starting_i = i, prediction=True, dilate=True)
    model.OutputReconstruction(data_in[i:i + batch_size], save_path=f"output_figures/UnetReconSingleOLossImageThresholdBalancedWeights_500Epochs_early_stop_reconstructed/output_img", starting_i = i)
    model.OutputReconstruction(data_in[i:i + batch_size], save_path=f"output_figures/UnetReconSingleOLossImageThresholdBalancedWeights_500Epochs_early_stop_reconstructed_dilated/output_img", starting_i = i, dilate=True)
