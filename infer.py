import torch
import torch.nn as nn
import argparse
from pathlib import Path 
from PIL import Image
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from model import SuperCNN2x

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 2x Super-Resolution inference and compare against bicubic upsampling."
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best_model.pt checkpoint.")
    parser.add_argument("--input-image", type=Path, required=True, help="Path to input image.")
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("outputs/comparison.png"),
        help="Where to save the side-by-side comparison image.",
    )
    parser.add_argument(
        "--scale-input-to",
        type=int,
        nargs=2,
        metavar=("HEIGHT", "WIDTH"),
        default=None,
        help="Optional (H, W) size to resize input image to before 2x upscaling (e.g., 64 64).",
    )
    return parser.parse_args()

@torch.no_grad()
def psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
    if pred.shape != target.shape:
        raise ValueError(f"Predicted and target tensors must have the same shape. Got {pred.shape} and {target.shape}.")
    mse = torch.mean((pred - target) ** 2)
    if mse == 0:
        return float('inf')
    psnr = 10 * torch.log10(max_val ** 2 / mse)
    return psnr.item()


def infer_num_features(state_dict: dict[str, torch.Tensor], default: int = 64) -> int:
    for tensor in state_dict.values():
        if isinstance(tensor, torch.Tensor) and tensor.ndim == 4 and tensor.shape[1] == 3:
            return int(tensor.shape[0])
    return default


def load_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, map_location=device)
    num_features = infer_num_features(state_dict)
    model = SuperCNN2x(num_features=num_features).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


@torch.no_grad()
def main():
    args = parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {args.checkpoint}")
    if not args.input_image.exists():
        raise FileNotFoundError(f"Input image file not found: {args.input_image}")
    if args.input_image.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported input image format: {args.input_image.suffix}. Supported formats: {IMAGE_EXTENSIONS}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model(args.checkpoint,device)

    lr_image = Image.open(args.input_image).convert('RGB')

    if args.scale_input_to:
        if len(args.scale_input_to) != 2:
            raise ValueError("scale-input-to must be two integers: HEIGHT WIDTH")
        target_height, target_width = args.scale_input_to
        if target_height <= 0 or target_width <= 0:
            raise ValueError("scale-input-to dimensions must be positive integers.")
        lr_image = TF.resize(
            lr_image, 
            (target_height, target_width),
              interpolation=TF.InterpolationMode.BICUBIC
              )
    

    # Convert RGB image to (1, 3, H, W) tensor
    lr_tensor = TF.to_tensor(lr_image).unsqueeze(0).to(device) 

    # Perform inference
    hr_tensor = model(lr_tensor).squeeze(0).clamp(0.0, 1.0).cpu()  # (3, 2H, 2W)

    _, _, h, w = lr_tensor.shape
    bicubic_tensor = (
        TF.resize(
            lr_tensor.squeeze(0).cpu(),
            [h * 2, w * 2],
            interpolation=TF.InterpolationMode.BICUBIC,
            antialias=True,
        )
        .clamp(0.0, 1.0)
    )

    # Pixel-level comparison between CNN SR and bicubic baseline
    l1_diff = F.l1_loss(hr_tensor, bicubic_tensor).item()
    psnr_vs_bicubic = psnr(hr_tensor, bicubic_tensor)

    # Build a side-by-side comparison strip: [Bicubic 2x | CNN SR 2x]
    bicubic_pil = TF.to_pil_image(bicubic_tensor)
    hr_pil = TF.to_pil_image(hr_tensor)

    out_w, out_h = hr_pil.size
    side_by_side = Image.new("RGB", (out_w * 2, out_h))
    side_by_side.paste(bicubic_pil, (0, 0))
    side_by_side.paste(hr_pil, (out_w, 0))

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    side_by_side.save(args.output_path)

    print(f"Device: {device} | Input shape: {tuple(lr_tensor.shape)} -> Output shape: {tuple(hr_tensor.shape)}")
    print(f"L1 diff (CNN vs. Bicubic): {l1_diff:.5f} | PSNR (CNN vs. Bicubic): {psnr_vs_bicubic:.2f} dB")
    print(f"Saved side-by-side image [Bicubic | CNN] to: {args.output_path}")

if __name__ == '__main__':
    main()
