import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalTimeConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=(1, kernel_size), padding=0, bias=False)

    def forward(self, x):
        return self.conv(F.pad(x, (self.kernel_size - 1, 0, 0, 0)))


class CausalTimePool2d(nn.Module):
    def __init__(self, kernel_size=3, stride=2):
        super().__init__()
        self.kernel_size = kernel_size
        self.pool = nn.MaxPool2d(kernel_size=(1, kernel_size), stride=(1, stride), padding=0)

    def forward(self, x):
        return self.pool(F.pad(x, (self.kernel_size - 1, 0, 0, 0)))


class Causal_Audio_Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.relu = nn.ReLU()

        self.m_3 = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.bn_m_3 = nn.BatchNorm2d(out_channels, momentum=0.01, eps=0.001)
        self.t_3 = CausalTimeConv2d(out_channels, out_channels, kernel_size=3)
        self.bn_t_3 = nn.BatchNorm2d(out_channels, momentum=0.01, eps=0.001)

        self.m_5 = nn.Conv2d(in_channels, out_channels, kernel_size=(5, 1), padding=(2, 0), bias=False)
        self.bn_m_5 = nn.BatchNorm2d(out_channels, momentum=0.01, eps=0.001)
        self.t_5 = CausalTimeConv2d(out_channels, out_channels, kernel_size=5)
        self.bn_t_5 = nn.BatchNorm2d(out_channels, momentum=0.01, eps=0.001)

        self.last = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.bn_last = nn.BatchNorm2d(out_channels, momentum=0.01, eps=0.001)

    def forward(self, x):
        x_3 = self.relu(self.bn_m_3(self.m_3(x)))
        x_3 = self.relu(self.bn_t_3(self.t_3(x_3)))

        x_5 = self.relu(self.bn_m_5(self.m_5(x)))
        x_5 = self.relu(self.bn_t_5(self.t_5(x_5)))

        return self.relu(self.bn_last(self.last(x_3 + x_5)))


class CausalTimeConv3d(nn.Module):
    """Causal temporal convolution."""
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, 1, 1),
            padding=0,
            bias=False,
        )

    def forward(self, x):
        x = F.pad(
            x,
            (0, 0, 0, 0, self.kernel_size - 1, 0),
        )
        return self.conv(x)


class Causal_Visual_Block1(nn.Module):
    """Block 1: spatial convolution + causal temporal convolution."""
    def __init__(self, in_channels, out_channels, is_down=False):
        super().__init__()

        stride = (1, 2, 2) if is_down else (1, 1, 1)
        self.relu = nn.ReLU()

        self.s_3 = nn.Conv3d(
            in_channels, out_channels,
            kernel_size=(1, 3, 3),
            stride=stride, padding=(0, 1, 1), bias=False,
        )
        self.bn_s_3 = nn.BatchNorm3d(
            out_channels, momentum=0.01, eps=0.001,
        )
        self.t_3 = CausalTimeConv3d(
            out_channels, out_channels, kernel_size=3,
        )
        self.bn_t_3 = nn.BatchNorm3d(
            out_channels, momentum=0.01, eps=0.001,
        )

        self.s_5 = nn.Conv3d(
            in_channels, out_channels,
            kernel_size=(1, 5, 5),
            stride=stride, padding=(0, 2, 2), bias=False,
        )
        self.bn_s_5 = nn.BatchNorm3d(
            out_channels, momentum=0.01, eps=0.001,
        )
        self.t_5 = CausalTimeConv3d(
            out_channels, out_channels, kernel_size=5,
        )
        self.bn_t_5 = nn.BatchNorm3d(
            out_channels, momentum=0.01, eps=0.001,
        )

        self.last = nn.Conv3d(
            out_channels, out_channels, kernel_size=1, bias=False,
        )
        self.bn_last = nn.BatchNorm3d(
            out_channels, momentum=0.01, eps=0.001,
        )

    def forward(self, x):
        a = self.relu(self.bn_s_3(self.s_3(x)))
        a = self.relu(self.bn_t_3(self.t_3(a)))

        b = self.relu(self.bn_s_5(self.s_5(x)))
        b = self.relu(self.bn_t_5(self.t_5(b)))

        return self.relu(self.bn_last(self.last(a + b)))


class Visual_Block(nn.Module):
    """Blocks 2 and 3: spatial-only convolutions."""
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.relu = nn.ReLU()

        self.s_3 = nn.Conv3d(
            in_channels, out_channels,
            kernel_size=(1, 3, 3),
            padding=(0, 1, 1), bias=False,
        )
        self.bn_s_3 = nn.BatchNorm3d(
            out_channels, momentum=0.01, eps=0.001,
        )

        self.s_5 = nn.Conv3d(
            in_channels, out_channels,
            kernel_size=(1, 5, 5),
            padding=(0, 2, 2), bias=False,
        )
        self.bn_s_5 = nn.BatchNorm3d(
            out_channels, momentum=0.01, eps=0.001,
        )

        self.last = nn.Conv3d(
            out_channels, out_channels, kernel_size=1, bias=False,
        )
        self.bn_last = nn.BatchNorm3d(
            out_channels, momentum=0.01, eps=0.001,
        )

    def forward(self, x):
        a = self.relu(self.bn_s_3(self.s_3(x)))
        b = self.relu(self.bn_s_5(self.s_5(x)))
        return self.relu(self.bn_last(self.last(a + b)))


class visual_encoder(nn.Module):
    def __init__(self):
        super().__init__()

        # Only Block 1 performs temporal modeling.
        self.block1 = Causal_Visual_Block1(
            1, 32, is_down=True,
        )
        self.pool1 = nn.MaxPool3d(
            kernel_size=(1, 3, 3),
            stride=(1, 2, 2),
            padding=(0, 1, 1),
        )

        self.block2 = Visual_Block(32, 64)
        self.pool2 = nn.MaxPool3d(
            kernel_size=(1, 3, 3),
            stride=(1, 2, 2),
            padding=(0, 1, 1),
        )

        self.block3 = Visual_Block(64, 128)
        self.maxpool = nn.AdaptiveMaxPool2d((1, 1))

        self._initialize_weights()

    def forward(self, x):
        # Input: [B, 1, T, H, W]
        x = self.pool1(self.block1(x))
        x = self.pool2(self.block2(x))
        x = self.block3(x)

        # [B, 128, T, H', W'] -> [B, T, 128, H', W']
        x = x.transpose(1, 2)

        batch_size, seq_len, channels, height, width = x.shape
        x = x.reshape(
            batch_size * seq_len, channels, height, width,
        )
        x = self.maxpool(x)

        # Output: [B, T, 128]
        return x.reshape(batch_size, seq_len, channels)

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(module.weight)
            elif isinstance(module, nn.BatchNorm3d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)


                
class audio_encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = Causal_Audio_Block(1, 32)
        self.pool1 = CausalTimePool2d(kernel_size=3, stride=2)

        self.block2 = Causal_Audio_Block(32, 64)
        self.pool2 = CausalTimePool2d(kernel_size=3, stride=2)

        self.block3 = Causal_Audio_Block(64, 128)
        self._initialize_weights()

    def forward(self, x):
        x = self.pool1(self.block1(x))
        x = self.pool2(self.block2(x))
        x = self.block3(x)
        return torch.mean(x, dim=2).transpose(1, 2)

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
