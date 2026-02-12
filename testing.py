import numpy as np
from PIL import Image
import torch
import matplotlib.pyplot as plt
import models.UNet.UNet as UNet
import models.UNetAttention.UNetAttention as UNetAttention
import models.UNetRecon.UNetRecon as UNetRecon
import models.UNetRecon.UNetReconSingleO as UNetReconSingleO
import models.UNetRecon.UNetReconSingleOLossImage as UNetReconSingleOLossImage

model = UNetReconSingleOLossImage.UNetReconSingleOLossImage(1, 1)
# model.cuda()
model.load_state_dict(torch.load(f"model_weights/UnetReconSingleOLossImageThresholdBalancedWeights_500Epochs.pth", map_location="cpu"))
model.eval()

def get_dataset(in_dataset_filename="npy/in_pix.npy", out_dataset_filename="npy/out_pix.npy"):
    if in_dataset_filename[-3:] == "npz":
        data_in = np.load(in_dataset_filename)
        data_in = data_in[next(iter(data_in.keys()))] / 255
    else:
        data_in = np.load(in_dataset_filename) / 255  # Binary Image Shape    - Want [0, 1]
        # [B, H, W, 1]
        # TODO : Fix npz to be compressed & unsqueezed to match npy files
        data_in = np.squeeze(data_in, -1)

    if out_dataset_filename[-3:] == "npz":
        data_out = np.load(out_dataset_filename)
        data_out = data_out[next(iter(data_out.keys()))] / 255
    else:
        data_out = np.load(out_dataset_filename) / 255  # GT                  - Want [0, 1]
        # [B, H, W, 1]
        # TODO : Fix npz to be compressed & unsqueezed to match npy files
        data_out = np.squeeze(data_out, -1)

    return data_in, data_out


data_in, data_out = get_dataset(out_dataset_filename=f"npy/circle_GT.npz")

data_in = torch.Tensor(data_in[:5]).unsqueeze(1)


for i in range(data_in.shape[0]):
    im = Image.fromarray((data_in[i, 0].numpy() * 255).astype(np.uint8))
    im.save(f"output_figures/TEST_TEMP/img_{i}.png")

model.OutputImages(data_in, save_path=f"output_figures/TEST_TEMP/output_img_pred")
model.OutputImages(data_in, save_path=f"output_figures/TEST_TEMP/output_img_binary", prediction=True)
model.OutputReconstruction(data_in, save_path=f"output_figures/TEST_TEMP/output_img_reconstructed")

exit()

output = model(data_in)

output = output[3]

output = output.squeeze(1)

predicted = (torch.sigmoid(output) > 0.5).numpy()

for i in range(predicted.shape[0]):
    im = Image.fromarray((predicted[i]).astype(np.uint8))
    im.save(f"output_figures/UNetRecon500Epochs/recon_img_{i}.png")