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


class MultiHeadUNetPP(nn.Module):
    """
    UNet style encoder decoder with a shared backbone and multiple output heads.

    It follows the idea of a shared encoder and decoder that produces a
    high resolution feature map. Separate heads then predict different tasks
    from this shared feature map.
    """
    def __init__(
        self,
        in_channels: int,
        base_channels: int,
        num_classes_head_a: int,
        num_classes_head_b: int,
        num_classes_head_c: int = 0,
        bilinear: bool = True,
    ):
        """
        Args:
            in_channels: number of channels in the input image
            base_channels: number of feature maps in the first encoder layer
            num_classes_head_a: classes for head A (set 0 to disable)
            num_classes_head_b: classes for head B (set 0 to disable)
            num_classes_head_c: classes for head C (optional, 0 to disable)
            bilinear: if True use bilinear upsampling, else transposed convs
        """
        super().__init__()
        self.num_classes_head_a = num_classes_head_a
        self.num_classes_head_b = num_classes_head_b
        self.num_classes_head_c = num_classes_head_c

        # Encoder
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

        # Task specific heads operating on the final shared feature map
        if num_classes_head_a > 0:
            self.head_a = nn.Conv2d(base_channels, num_classes_head_a, kernel_size=1)
        else:
            self.head_a = None

        if num_classes_head_b > 0:
            self.head_b = nn.Conv2d(base_channels, num_classes_head_b, kernel_size=1)
        else:
            self.head_b = None

        if num_classes_head_c > 0:
            self.head_c = nn.Conv2d(base_channels, num_classes_head_c, kernel_size=1)
        else:
            self.head_c = None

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

        # Shared high resolution feature map
        out_a = self.head_a(x) if self.head_a is not None else None
        out_b = self.head_b(x) if self.head_b is not None else None
        out_c = self.head_c(x) if self.head_c is not None else None

        return out_a, out_b, out_c