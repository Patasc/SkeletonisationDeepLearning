import numpy as np
from PIL import Image
import torch

def get_dataset(in_dataset_filename="npy/in_pix.npy", out_dataset_filename="npy/out_pix.npy"):
    data_in = np.load(in_dataset_filename)    # Binary Image Shape    - Want [0, 1]
    data_out = np.load(out_dataset_filename)  # GT                    - Want [0, 1]

    # [B, H, W, 1]
    d_i = np.squeeze(data_in, -1)
    d_o = np.squeeze(data_out, -1)

    return d_i, d_o


data_in, data_out = get_dataset()

print(data_in.shape)

data_in[data_in > 0] = 255

for i in range(data_in.shape[0]):
    im = Image.fromarray((data_in[i]).astype(np.uint8))
    im.save(f"npy/input_images/input_img_{i}.png")