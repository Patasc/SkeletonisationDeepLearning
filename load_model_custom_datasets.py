import numpy as np
from PIL import Image
import torch
import matplotlib.pyplot as plt
import models.UNet.UNet as UNet
import models.UNetAttention.UNetAttention as UNetAttention
import models.UNetRecon.UNetRecon as UNetRecon
import models.UNetRecon.UNetReconSingleO as UNetReconSingleO
import models.UNetRecon.UNetReconSingleOLossImage as UNetReconSingleOLossImage

import os

model = UNetReconSingleOLossImage.UNetReconSingleOLossImage(1, 1)
# model.cuda()
model.load_state_dict(torch.load(f"model_weights/UnetReconSingleOLossImageThresholdBalancedWeights_500Epochs.pth", map_location="cpu"))
model.eval()

def get_dataset():
    filenames_in = [f for f in os.listdir("npy/Animal2000-Original") if os.path.isfile(f"npy/Animal2000-Original/{f}")]
    filenames_gt = [f for f in os.listdir("npy/Animal2000-GT") if os.path.isfile(f"npy/Animal2000-GT/{f}")]

    data_in = [np.array(Image.open(f"npy/Animal2000-Original/{f}")) for f in filenames_in]
    data_out = [np.array(Image.open(f"npy/Animal2000-GT/{f}")) for f in filenames_gt]

    return data_in, data_out


data_in, data_out = get_dataset()

for i in range(1990, len(data_in)):
    input_data = torch.Tensor(np.array(data_in[i])).unsqueeze(0).unsqueeze(0)

    im = Image.fromarray((np.array(data_in[i]) * 255).astype(np.uint8))
    im.save(f"output_figures/TEST_TEMP/img_{i}.png")

    model.OutputImages(input_data, save_path=f"output_figures/TEST_TEMP/output_img_pred", starting_i=i)
    model.OutputImages(input_data, save_path=f"output_figures/TEST_TEMP/output_img_binary", prediction=True, starting_i=i)
    model.OutputReconstruction(input_data, save_path=f"output_figures/TEST_TEMP/output_img_reconstructed", starting_i=i)
