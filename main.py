import argparse
import gc

import models.UNet.UNet as UNet
import models.UNetAttention.UNetAttention as UNetAttention
import models.DoubleUNet.DoubleUNet as DoubleUNet
import models.DoubleUNetAttention.DoubleUNetAttention as DoubleUNetAttention
import models.UNetRecon.UNetReconSingleO as UNetReconSingleO
import models.UNetRecon.UNetReconSingleOLossImage as UNetReconSingleOLossImage

from utils import *

models = {v.__name__.lower(): v for v in [
    UNet.UNet,
    UNetAttention.UNetAttention,
    DoubleUNet.DoubleUNet,
    DoubleUNetAttention.DoubleUNetAttention,
    UNetReconSingleO.UNetReconSingleO,
    UNetReconSingleOLossImage.UNetReconSingleOLossImage
]}


if not torch.cuda.is_available():
    print(f"CUDA not available, stopping training.")
    exit()

# noinspection SpellCheckingInspection
parser = argparse.ArgumentParser(description="PyTorch UNet Skelneton")
parser.add_argument("model_name", type=str, help="Model name")
parser.add_argument("epochs", type=int, help="Number of epochs")
parser.add_argument("model_weight_filename", type=str, help="Name of file containing weights of trained model", default="model_result")
parser.add_argument("in_dataset_filename", type=str, help="Filepath to input dataset", default="npy/in_pix.npy")
parser.add_argument("out_dataset_filename", type=str, help="Filepath to output dataset", default="npy/out_pix.npy")
args = parser.parse_args()

if args.model_name.lower() not in models:
    raise ModuleNotFoundError("Requested model does not exist.")


epoch_max = args.epochs
model_weight_filename = args.model_weight_filename

train_loader, val_loader, test_loader = get_datasets(in_dataset_filename=args.in_dataset_filename, out_dataset_filename=args.out_dataset_filename)

model = models[args.model_name.lower()](1, 1)
model.cuda()

opt = torch.optim.Adam(model.parameters())

train_losses = []
val_losses = []
test_losses = []

train_f1 = []
val_f1 = []
test_f1 = []

val_counter = 0
best_val_loss = 1e3
min_delta = 1e-4

epochs_counter = 0
early_stop = False

while epochs_counter < epoch_max and not early_stop:
    epochs_counter += 1
    print(f"--- Epoch {epochs_counter} ---")

    model.train()
    train_loss = 0
    val_loss = 0
    test_loss = 0


    train_TP, train_FP, train_FN = 0, 0, 0
    val_TP, val_FP, val_FN = 0, 0, 0
    test_TP, test_FP, test_FN = 0, 0, 0

    for x, y in train_loader:
        x, y = x.cuda(), y.cuda()
        opt.zero_grad()

        x = x.unsqueeze(1)      # (B, 1, H, W)
        y = y.unsqueeze(1)      # (B, 1, H, W)

        y_hat, loss_score = model.CalculateLossAndStep(x, y, model, opt)[0:2]
        train_loss += loss_score

        a, b, c = get_f1_from_ys(y_hat, y)
        train_TP += a
        train_FP += b
        train_FN += c


    for x, y in val_loader:
        x, y = x.cuda(), y.cuda()

        x = x.unsqueeze(1)  # (B, 1, H, W)
        y = y.unsqueeze(1)  # (B, 1, H, W)

        y_hat, loss_score = model.CalculateLoss(x, y, model)[0:2]
        val_loss += loss_score

        a, b, c = get_f1_from_ys(y_hat, y)
        val_TP += a
        val_FP += b
        val_FN += c

    for x, y in test_loader:
        x, y = x.cuda(), y.cuda()

        x = x.unsqueeze(1)  # (B, 1, H, W)
        y = y.unsqueeze(1)  # (B, 1, H, W)

        y_hat, loss_score = model.CalculateLoss(x, y, model)[0:2]
        test_loss += loss_score

        a, b, c = get_f1_from_ys(y_hat, y)
        test_TP += a
        test_FP += b
        test_FN += c

    print(f"{train_TP=}\t{train_FP=}\t{train_FN=}")
    print(f"{val_TP=}\t\t{val_FP=}\t\t{val_FN=}")
    print(f"{test_TP=}\t\t{test_FP=}\t\t{test_FN=}")

    train_losses.append((train_loss / len(train_loader)) * 10)
    val_losses.append((val_loss / len(val_loader)) * 10)
    test_losses.append((test_loss / len(test_loader)) * 10)

    train_f1.append(calc_f1(train_TP, train_FP, train_FN))
    val_f1.append(calc_f1(val_TP, val_FP, val_FN))
    test_f1.append(calc_f1(test_TP, test_FP, test_FN))

    print(f"\nTrain loss: {train_losses[-1]:.4f}, Val loss: {val_losses[-1]:.4f}, Test loss: {val_losses[-1]:.4f}")
    print(f"Train F1: {train_f1[-1]:.4f}, Val F1: {val_f1[-1]:.4f}, Test F1: {test_f1[-1]:.4f}")

    if epochs_counter % 10 == 0:
        plot_graph(train_losses, val_losses, test_losses, train_f1, val_f1, test_f1, model_weight_filename)

    if val_losses[-1] > best_val_loss + min_delta:
        val_counter += 1
    else:
        val_counter = 0
        if val_losses[-1] < best_val_loss:
            best_val_loss = val_losses[-1]
            torch.save(model.state_dict(), f"./model_weights/{model_weight_filename}_early_stop.pth")

    if val_counter >= 20:
        print(f"Tried stopping at epoch {epochs_counter} since {epochs_counter - val_counter}")

plot_graph(train_losses, val_losses, test_losses, train_f1, val_f1, test_f1, model_weight_filename)
torch.save(model.state_dict(), f"./model_weights/{model_weight_filename}.pth")

del model
torch.cuda.empty_cache()
gc.collect()
