import argparse
from pathlib import Path
from epoch import train_one_epoch, evaluate
from model import SuperCNN2x
from dataset import create_dataloader
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 2x Super-Resolution CNN in PyTorch.")
    parser.add_argument("--train-dir", type=Path, required=True, help="Path to training images folder.")
    parser.add_argument("--val-dir", type=Path, required=True, help="Path to validation images folder.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for Adam.")
    parser.add_argument("--hr-patch-size", type=int, default=128, help="Target HR patch size (divisible by 2).")
    parser.add_argument("--num-features", type=int, default=64, help="Hidden channels in SuperResCNN2x.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes.")
    parser.add_argument("--checkpoint-path", type=Path, default=Path("checkpoints/best_model.pt"))
    parser.add_argument("--plot-path", type=Path, default=Path("checkpoints/loss_curve.png"))
    return parser.parse_args()


def plot_losses(train_losses: list[float], val_losses: list[float], plot_path: Path) -> None:
    epochs = range(1, len(train_losses) + 1)
    plot_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 4.5))
    plt.plot(epochs, train_losses, label="Train L1 Loss")
    plt.plot(epochs, val_losses, label="Val L1 Loss")
    plt.xlabel("Epoch")
    plt.ylabel("L1 Loss")
    plt.title("2x Super-Resolution CNN Loss Curve")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()

def main():
    args = parse_args()
    print(f"Training with arguments: {args}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda" 
    
    # Ensure checkpoint directory exists
    args.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = create_dataloader(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=pin_memory
    )

    model = SuperCNN2x(num_features=args.num_features).to(device)

    loss = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    best_val_loss = float("inf")
    train_losses = []
    val_losses = []
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(train_loader, model, loss, optimizer, device)
        val_loss = evaluate(val_loader, model, loss, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        # Save the best model based on validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), args.checkpoint_path)
            print(f"Saved best model with Val Loss: {best_val_loss:.4f} at {args.checkpoint_path}")
    
        print(f"Epoch [{epoch}/{args.epochs}] - Train Loss: {train_loss:.5f}, Val Loss: {val_loss:.5f}, Best Val Loss: {best_val_loss:.5f}")
    
    # Plot the training and validation losses
    plot_losses(train_losses, val_losses, args.plot_path)
    print(f"Training completed. Loss curve saved at {args.plot_path}")

if __name__ == "__main__":
    main()