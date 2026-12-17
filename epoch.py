import torch
import torch.nn as nn
import torch.optim as optim

def train_one_epoch(
        dataloader: torch.utils.data.DataLoader,
        model: torch.nn.Module,
        criterion: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device
):
    model.train()
    running_loss = 0.0
    for lr_images, hr_images in dataloader:
        lr_images = lr_images.to(device)
        hr_images = hr_images.to(device)
        optimizer.zero_grad()
        pred = model(lr_images)
        loss = criterion(pred, hr_images)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * lr_images.size(0)

    epoch_loss = running_loss / len(dataloader.dataset)
    return epoch_loss

@torch.no_grad()
def evaluate(
        dataloader: torch.utils.data.DataLoader,
        model: torch.nn.Module,
        criterion: torch.nn.Module,
        device: torch.device
):
    model.eval()
    running_loss = 0.0
    for lr_images, hr_images in dataloader:
        lr_images = lr_images.to(device)
        hr_images = hr_images.to(device)
        pred = model(lr_images)
        loss = criterion(pred, hr_images)
        running_loss += loss.item() * lr_images.size(0)

    epoch_loss = running_loss / len(dataloader.dataset)
    return epoch_loss