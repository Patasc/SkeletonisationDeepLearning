import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

n = 461

original = np.array(Image.open(f"npy/input_images/input_img_{n}.png"))

a = False

if a:
    gt = np.array(Image.open(f"output_figures/TEST_TEMP/voronoi_{n}.png").convert("L")).T
    gt = np.flip(gt, 1)
    gt[gt < 255] = 0
    gt = 255 - gt
else:
    gt = np.array(Image.open(f"npy/input_GT/GT_img_{n}.png"))

thumb = original.copy()
thumb[thumb == gt] = 0

thumb = Image.fromarray(thumb.astype(np.uint8))
thumb.save(f"output_figures/TEST_TEMP/img_{n}.png")
