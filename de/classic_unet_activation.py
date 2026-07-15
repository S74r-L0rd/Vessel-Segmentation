"""
Classic UNET architecture taken from https://medium.com/@AIchemizt/u-net-architecture-explained-a-simple-guide-with-pytorch-code-fc33619f2b75 
Population definition for running DE.

Differences are in activation functions:
- ReLU
- leaky ReLU
- parametric ReLU

Controlled:
- classic unet structure
- kernel size = 3x3
- in/out channel sizes
"""

import torch
import torch.nn as nn

# base UNET implementation without specification of activation function
class Default():
    class conv2(nn.Module):
        def __init__(self, in_c, out_c, activation):
            super().__init__()

            # 1st convolution
            self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)
            self.bn1 = nn.BatchNorm2d(out_c) 

            # 2nd convolution
            self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm2d(out_c)

            # Default activation
            self.relu1 = activation()
            self.relu2 = activation()

        def forward(self, inputs):
            x = self.conv1(inputs)
            x = self.bn1(x)
            x = self.relu1(x)

            x = self.conv2(x)
            x = self.bn2(x)
            x = self.relu2(x)

            return x
        
    class encoder(nn.Module):
        def __init__(self, in_c, out_c, activation):
            super().__init__()
            self.conv = Default.conv2(in_c, out_c, activation)  # learn features
            self.pool = nn.MaxPool2d((2, 2))  # reduce size by half

        def forward(self, inputs):
            x = self.conv(inputs)  # feature map
            p = self.pool(x)  # downsampled map
            return x, p  # x for skip connection
    
    class decoder(nn.Module):
        def __init__(self, in_c, out_c, activation):
            super().__init__()
            self.up = nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2)  # upsampling
            self.conv = Default.conv2(out_c + out_c, out_c, activation)  # upsampled + skip features

        def forward(self, inputs, skip):
            x = self.up(inputs)  # upsample
            x = torch.cat([x, skip], dim=1)  # add skip connection
            x = self.conv(x)  # learn details
            return x

    class unet(nn.Module):
        def __init__(self, activation):
            super().__init__()

            # encoder: shrink image, increase channels
            self.e1 = Default.encoder(6, 64, activation)  # change in and out channels depending on needs?
            self.e2 = Default.encoder(64, 128, activation)
            self.e3 = Default.encoder(128, 256, activation)
            self.e4 = Default.encoder(256, 512, activation)

            # bottleneck
            self.b = Default.conv2(512, 1024, activation) 

            # decoder: grow image, use skip connections
            self.d1 = Default.decoder(1024, 512, activation)
            self.d2 = Default.decoder(512, 256, activation)
            self.d3 = Default.decoder(256, 128, activation)
            self.d4 = Default.decoder(128, 64, activation)
            
            # final output: 1 output channel for binary segmentation
            self.output = nn.Conv2d(64, 1, kernel_size=1)

        def forward(self, inputs):
            # encoder
            s1, p1 = self.e1(inputs)
            s2, p2 = self.e2(p1)
            s3, p3 = self.e3(p2)
            s4, p4 = self.e4(p3)

            # bottleneck
            b = self.b(p4)

            # decoder
            d1 = self.d1(b, s4)
            d2 = self.d2(d1, s3)
            d3 = self.d3(d2, s2)
            d4 = self.d4(d3, s1)

            # final prediction
            outputs = self.output(d4)
            return outputs

# model_ReLU = Default.unet(nn.RelU())
# model_leaky = Default.unet(nn.LeakyReLU(negative_slope=0.01))
# model_parametric = Default.unet(nn.PReLU())