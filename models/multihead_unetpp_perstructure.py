import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two consecutive conv-batchnorm-relu blocks."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Down(nn.Module):
    """Downsampling block, maxpool then DoubleConv."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Up(nn.Module):
    """Upsampling block, upsample then DoubleConv with skip."""
    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels)
        else:
            # transposed conv for learnable upsampling
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2,
                                         kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)

        # handle odd sizes
        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)
        if diff_y != 0 or diff_x != 0:
            x1 = nn.functional.pad(
                x1,
                [diff_x // 2, diff_x - diff_x // 2,
                 diff_y // 2, diff_y - diff_y // 2],
            )

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class MultiBinaryHeadUNetPP(nn.Module):
    """
    UNet-style encoder-decoder with a shared backbone and
    multiple independent binary heads, one per structure.

    Each head predicts 2 classes: background vs that structure.
    """
    def __init__(
        self,
        in_channels: int,
        base_channels: int,
        head_names,
        bilinear: bool = True,
        num_classes_per_head: int = 2,
    ):
        """
        Args:
            in_channels: number of channels in the input image
            base_channels: number of feature maps in the first encoder layer
            head_names: iterable of strings, one per structure, used as keys
                        for the output dict, for example:
                        ['large_vessel', 'capillary', 'faz', 'artery', 'vein']
            bilinear: if True use bilinear upsampling, else transposed convs
            num_classes_per_head: typically 2 (background vs structure)
        """
        super().__init__()
        self.head_names = list(head_names)
        self.num_classes_per_head = num_classes_per_head

        # Encoder (same as your MultiHeadUNetPP)
        self.inc = DoubleConv(in_channels, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        self.down4 = Down(base_channels * 8, base_channels * 8)

        # Decoder
        factor = 2 if bilinear else 1
        self.up1 = Up(base_channels * 8 + base_channels * 8,
                      base_channels * 4 // factor, bilinear)
        self.up2 = Up(base_channels * 4 + base_channels * 4 // factor,
                      base_channels * 2 // factor, bilinear)
        self.up3 = Up(base_channels * 2 + base_channels * 2 // factor,
                      base_channels // factor, bilinear)
        self.up4 = Up(base_channels + base_channels // factor,
                      base_channels, bilinear)

        # One binary head per structure
        self.heads = nn.ModuleDict({
            name: nn.Conv2d(base_channels, num_classes_per_head, kernel_size=1)
            for name in self.head_names
        })

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Decoder with skips
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        # Shared high resolution feature map -> per-structure binary heads
        outputs = {name: head(x) for name, head in self.heads.items()}
        return outputs
