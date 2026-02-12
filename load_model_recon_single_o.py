import argparse
import gc

import models.UNetRecon.UNetReconSingleOLossImage as UNetReconSingleOLossImage

from utils import *


train_loader, val_loader, test_loader = get_datasets(out_dataset_filename="npy/circle_GT.npz")

model = UNetReconSingleOLossImage.UNetReconSingleOLossImage(1, 1)
model.cuda()
model.load_state_dict(torch.load(f"model_weights/UnetReconSingleOLossImageThresholdBalancedWeights_500Epochs_early_stop.pth", map_location=torch.device('cuda')))
model.eval()

train_losses = []
val_losses = []
test_losses = []

train_f1 = []
val_f1 = []
test_f1 = []

val_counter = 0
best_val_loss = float('inf')
min_delta = 1e-4

def do():
    train_loss = 0
    val_loss = 0
    test_loss = 0

    train_TP, train_FP, train_FN = 0, 0, 0
    val_TP, val_FP, val_FN = 0, 0, 0
    test_TP, test_FP, test_FN = 0, 0, 0

    for x, y in train_loader:
        x, y = x.cuda(), y.cuda()

        x = x.unsqueeze(1)      # (B, 1, H, W)
        y = y.unsqueeze(1) * 255      # (B, 1, H, W)

        y_hat, loss_score = model.CalculateLoss(x, y, model)[0:2]
        train_loss += loss_score

        a, b, c = get_f1_from_ys(y_hat, y > 0, 0.95)
        train_TP += a
        train_FP += b
        train_FN += c


    for x, y in val_loader:
        x, y = x.cuda(), y.cuda()

        x = x.unsqueeze(1)  # (B, 1, H, W)
        y = y.unsqueeze(1) * 255  # (B, 1, H, W)

        y_hat, loss_score = model.CalculateLoss(x, y, model)[0:2]
        val_loss += loss_score

        a, b, c = get_f1_from_ys(y_hat, y > 0, 0.95)
        val_TP += a
        val_FP += b
        val_FN += c

    for x, y in test_loader:
        x, y = x.cuda(), y.cuda()

        x = x.unsqueeze(1)  # (B, 1, H, W)
        y = y.unsqueeze(1) * 255  # (B, 1, H, W)

        y_hat, loss_score = model.CalculateLoss(x, y, model)[0:2]
        test_loss += loss_score

        a, b, c = get_f1_from_ys(y_hat, y > 0, 0.95)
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


do()

del model
torch.cuda.empty_cache()
gc.collect()
