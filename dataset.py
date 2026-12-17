from torch.utils.data import Dataset, DataLoader
import torch
from pathlib import Path
from PIL import Image
import random
import torchvision.transforms.functional as TF


IMAGE_EXTENSIONS = ['.png', '.jpg', '.jpeg', '.webp']

class SuperResolutionDataset(Dataset):
    def __init__(self, 
            image_dir : str | Path,
            scale: int = 2,
            hr_patch_size: int = 128,
            augment: bool = True
        ):
        
        if hr_patch_size % scale != 0:
            raise ValueError(
                f"hr_patch_size must be divisible by scale. Got hr_patch_size={hr_patch_size}, scale={scale}"
                )
        self.image_paths = sorted(
            [p for p in Path(image_dir).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
        )
        if not self.image_paths:
            raise ValueError(f"No images found in {image_dir}. Supported extensions: {IMAGE_EXTENSIONS}")
        self.scale = scale
        self.hr_patch_size = hr_patch_size
        self.lr_patch_size = hr_patch_size // scale
        self.augment = augment

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        hr_image_path = self.image_paths[idx]
        with Image.open(hr_image_path) as img:
            hr_image = img.convert('RGB')

        width, height = hr_image.size
        
        if height < self.hr_patch_size or width < self.hr_patch_size:
            new_width = max(width, self.hr_patch_size)
            new_height = max(height, self.hr_patch_size)
            hr_image = TF.resize(hr_image, (new_height, new_width), interpolation=TF.InterpolationMode.BICUBIC)
            width, height = hr_image.size

        #Random crop of HR Image of size hr_patch_size x hr_patch_size
        top = random.randint(0, height - self.hr_patch_size)
        left = random.randint(0, width - self.hr_patch_size)
        hr_image = TF.crop(hr_image, top=top, left=left, height=self.hr_patch_size, width=self.hr_patch_size)

        if self.augment:
            if random.random() > 0.5:
                hr_image = TF.hflip(hr_image)
            if random.random() > 0.5:
                hr_image = TF.vflip(hr_image)

        # Downsample HR image to get LR image
        lr_image = TF.resize(
            hr_image, 
            (self.lr_patch_size, self.lr_patch_size),
              interpolation=TF.InterpolationMode.BICUBIC
              )
        
        # Convert to tensor and normalize to [0, 1]
        hr_tensor = TF.to_tensor(hr_image)
        lr_tensor = TF.to_tensor(lr_image)   

        return lr_tensor, hr_tensor
    

def create_dataloader(
    train_dir: str | Path,
    val_dir: str | Path,
    batch_size: int = 16,
    scale: int = 2,
    hr_patch_size: int = 128,
    augment: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> tuple[DataLoader, DataLoader]:
    train_ds = SuperResolutionDataset(
        image_dir=train_dir,
        scale=scale,
        hr_patch_size=hr_patch_size,
        augment=augment,
    )
    val_ds = SuperResolutionDataset(
        image_dir=val_dir,
        scale=scale,
        hr_patch_size=hr_patch_size,
        augment=False,
    )
    train_dataloader = DataLoader(
        dataset=train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_dataloader = DataLoader(
        dataset=val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_dataloader, val_dataloader