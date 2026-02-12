import numpy as np
import matplotlib.pyplot as plt
import math
import cv2
import datetime


def circle_ise(input_img):
    # In : (N, H, W)
    # Out : (N, H, W)
    # Max value allowed : 128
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
data_out[data_out > 0] = 255

img_shape = data_out[0].shape

bundle_n = 10

for c in range(0, data_in.shape[0], bundle_n):
    data_in_a = data_in[c:c+bundle_n]
    data_out_a = data_out[c:c+bundle_n]

    res = np.zeros(data_out_a.shape)

    for a in range(data_out_a.shape[0]):
        tmp1 = np.argwhere(data_out_a[a] == 255)

        for x, y in tmp1:
            temp_pad = np.zeros(img_shape)

            temp_pad[x, y] = 64

            temp_pad = np.array([temp_pad])

            res_circle = circle_ise(temp_pad)

            res_circle[data_in_a[a] == res_circle] = 0

            res[a, x, y] = 64

            if len(np.where(res_circle == 255)[0]) > 0:
                for i in range(64):
                    temp_pad = np.zeros(img_shape)

                    temp_pad[x, y] = i

                    temp_pad = np.array([temp_pad])

                    res_circle = circle_ise(temp_pad)

                    res_circle[data_in_a[a] == res_circle] = 0

                    if len(np.where(res_circle == 255)[0]) > 0:
                        break
                    else:
                        res[a, x, y] = i
            else:
                for i in range(64, 128):
                    temp_pad = np.zeros(img_shape)

                    temp_pad[x, y] = i

                    temp_pad = np.array([temp_pad])

                    res_circle = circle_ise(temp_pad)

                    res_circle[data_in_a[a] == res_circle] = 0

                    if len(np.where(res_circle == 255)[0]) > 0:
                        break
                    else:
                        res[a, x, y] = i

    np.savez_compressed(f"npy/circle_GT_tmp/Skeleton_Circle_GT_{c}_{c+bundle_n}", res)
    print(datetime.datetime.now())
    print(f"Saved : {c} - {c+bundle_n}")
