# N C H W

import numpy as np
import cv2
import matplotlib.pyplot as plt



def circle_ise(input_img):
    # In : (N, H, W)
    # Out : (N, H, W)
    output_img = np.zeros(input_img.shape)
    non_null_coords = np.column_stack((np.where(input_img > 0.05)))

    for coord in non_null_coords:
        radius_val = int(input_img[*coord])

        if radius_val != 0:
            cv2.circle(
                output_img[coord[0]],
                coord[1:][::-1],
                radius_val,
                color=255,
                thickness=-1  # outline only
            )

    return output_img


tmp = np.load('npy/circle_GT_tmp/Skeleton_Circle_GT_10_20.npz')
tmp = tmp[next(iter(tmp.keys()))]

plt.imshow(tmp[0], cmap='grey')
plt.show()

plt.imshow(circle_ise(np.array([tmp[0]]))[0], cmap='grey')
plt.show()


tmp = np.load("npy/in_pix.npy")
plt.imshow(tmp[0], cmap='grey')
plt.show()