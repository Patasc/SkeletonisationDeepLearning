import torch
import matplotlib.pyplot as plt
import numpy as np

import skimage.morphology as sk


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
        data_out = np.load(out_dataset_filename) / 255    # Binary Image Shape    - Want [0, 1]
        # [B, H, W, 1]
        # TODO : Fix npz to be compressed & unsqueezed to match npy files
        data_out = np.squeeze(data_out, -1)

    splits = (900, 1000)
    # 1219
    # 900
    # 100
    # 219

    # [B, H, W]
    train_data_in = torch.Tensor(data_in[:splits[0]])
    train_data_out = torch.Tensor(data_out[:splits[0]])

    val_data_in = torch.Tensor(data_in[splits[0]:splits[1]])
    val_data_out = torch.Tensor(data_out[splits[0]:splits[1]])

    test_data_in = torch.Tensor(data_in[splits[1]:])
    test_data_out = torch.Tensor(data_out[splits[1]:])

    # ([B, H, W], [B, H, W])
    train_dataset = torch.utils.data.TensorDataset(train_data_in, train_data_out)
    val_dataset = torch.utils.data.TensorDataset(val_data_in, val_data_out)
    test_dataset = torch.utils.data.TensorDataset(test_data_in, test_data_out)

    # ( [2, 64, H, W], ...)
    train_dataset = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_dataset = torch.utils.data.DataLoader(val_dataset, batch_size=64, shuffle=True)
    test_dataset = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=True)

    return train_dataset, val_dataset, test_dataset


def calc_f1(TP, FP, FN):
    if TP == 0:
        return 0

    precision = TP / (TP + FP)
    recall = TP / (TP + FN)

    F1 = (2 * precision * recall) / (precision + recall)

    return F1


def plot_graph(train_loss_array, val_loss_array, test_loss_array, f1_train_array, f1_val_array, f1_test_array, fig_name=None):
    plt.plot(f1_train_array, label="Train F1", linestyle='-')
    plt.plot(f1_val_array, label="Val F1", linestyle='-')
    plt.plot(f1_test_array, label="Test F1", linestyle='-')
    plt.legend()

    plt.xlabel("Epoch")

    plt.grid(True)
    plt.tight_layout()

    plt.title("F1 Score")


    if fig_name is not None:
        plt.savefig(f"figures/{fig_name}_f1_score")
    else:
        plt.show()

    plt.close()

    plt.plot(train_loss_array, label="Train Loss", linestyle='-')
    plt.plot(val_loss_array, label="Val Loss", linestyle='-')
    plt.plot(test_loss_array, label="Test Loss", linestyle='-')
    plt.legend()

    plt.xlabel("Epoch")
    plt.grid(True)
    plt.tight_layout()
    plt.title("Loss Score")

    if fig_name is not None:
        plt.savefig(f"figures/{fig_name}_loss_score")
    else:
        plt.show()

    plt.close()


def get_f1_from_ys(y_hat, y, threshold=0.5, dilate=False):
    predicted = (y_hat > threshold)

    y_hat_copy = predicted.float().detach().cpu().numpy()
    y_copy = y.detach().cpu().numpy()

    if dilate:
        footprint = np.array([[True, True, True], [True, False, True], [True, True, True]])

        dilated_y_hat = np.zeros_like(y_hat_copy)

        for i in range(y_hat_copy.shape[0]):
            dilated_y_hat[i, 0] = sk.dilation(y_hat_copy[i, 0], footprint=footprint)

        y_hat_copy[dilated_y_hat != y_hat_copy] = 0


    TP = np.where(np.logical_and(y_hat_copy == y_copy, y_hat_copy == 1), 1, 0).sum()
    FP = np.where(np.logical_and(y_hat_copy != y_copy, y_hat_copy == 1), 1, 0).sum()
    FN = np.where(np.logical_and(y_hat_copy != y_copy, y_hat_copy == 0), 1, 0).sum()

    return TP, FP, FN
