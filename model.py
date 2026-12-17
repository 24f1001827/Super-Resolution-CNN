import torch.nn as nn 
import torch

class SuperCNN2x(nn.Module):
    def __init__(self, num_channels: int = 3, num_features : int = 64):
        super(SuperCNN2x, self).__init__()
        scale = 2
        self.backbone = nn.Sequential(
            nn.Conv2d(num_channels, num_features, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(num_features, num_features, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        
        # PixelShuffle(r) rearranges (B, C * r^2, H, W) -> (B, C, H * r, W * r)
        self.upsample = nn.Sequential(
            nn.Conv2d(num_features, num_features * (scale ** 2), kernel_size=3, padding=1),
            nn.PixelShuffle(scale),
            nn.ReLU(),
        )
    def forward(self, lr_image: torch.Tensor) -> torch.Tensor:
        # lr_img: (B, 3, H, W)
        features = self.backbone(lr_image)
        hr_output = self.upsample(features)
        return hr_output