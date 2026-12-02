import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, causal=False):
        super().__init__()
        depthwise_conv = nn.Conv1d(
            in_channels, in_channels, kernel_size, stride=stride,
            padding=padding, dilation=dilation, groups=in_channels, bias=False,
        )
        pointwise_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)

        layers = [depthwise_conv]
        if causal:
            layers.append(Chomp1d(padding))
        layers.extend([nn.PReLU(), nn.BatchNorm1d(in_channels), pointwise_conv])
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        super().__init__()
        self.TCM_net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=1),
            nn.PReLU(num_parameters=1),
            nn.BatchNorm1d(out_channels),
            DepthwiseSeparableConv(
                in_channels=out_channels, out_channels=in_channels,
                kernel_size=kernel_size, stride=1,
                padding=(kernel_size - 1) * dilation, dilation=dilation, causal=True,
            ),
        )

    def forward(self, x):
        return self.TCM_net(x) + x


class TCNN_Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, init_dilation=3, num_layers=6):
        super().__init__()
        self.network = nn.Sequential(*[
            ResBlock(in_channels, out_channels, kernel_size, dilation=init_dilation**i)
            for i in range(num_layers)
        ])

    def forward(self, x):
        return self.network(x)


class PreEmphasis(nn.Module):
    def __init__(self, coef=0.97):
        super().__init__()
        self.register_buffer("flipped_filter", torch.tensor([-coef, 1.0], dtype=torch.float32).view(1, 1, 2))

    def forward(self, x):
        x = F.pad(x.unsqueeze(1), (1, 0), "reflect")
        return F.conv1d(x, self.flipped_filter).squeeze(1)


class TCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.torchfbank = nn.Sequential(
            PreEmphasis(),
            torchaudio.transforms.MelSpectrogram(
                sample_rate=16000, n_fft=512, win_length=400, hop_length=160,
                f_min=20, f_max=7600, window_fn=torch.hamming_window, n_mels=80,
            ),
        )
        self.TCNN_Block_1 = TCNN_Block(
            in_channels=80, out_channels=128, kernel_size=3, init_dilation=2, num_layers=3,
        )
        self.attention = nn.Sequential(
            nn.Conv1d(240, 128, kernel_size=1),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Tanh(),
            nn.Conv1d(128, 80, kernel_size=1),
            nn.Softmax(dim=2),
        )
        self.bn5 = nn.BatchNorm1d(160)
        self.fc6 = nn.Linear(160, 80)
        self.bn6 = nn.BatchNorm1d(80)

    def forward(self, x):
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=False):
                x = self.torchfbank(x) + 1e-6
                x = x.log()
                x = x - x.mean(dim=-1, keepdim=True)

        x = self.TCNN_Block_1(x)
        mean = x.mean(dim=2, keepdim=True)
        std = x.var(dim=2, keepdim=True).clamp(min=1e-4).sqrt()
        global_x = torch.cat([x, mean.expand_as(x), std.expand_as(x)], dim=1)
        weights = self.attention(global_x)

        mean = torch.sum(x * weights, dim=2)
        std = (torch.sum(x.square() * weights, dim=2) - mean.square()).clamp(min=1e-4).sqrt()
        x = torch.cat([mean, std], dim=1)
        x = self.bn5(x)
        x = self.fc6(x)
        return self.bn6(x)


class AttentiveScore(nn.Module):
    def __init__(self, input_dim=208):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv1d(input_dim, input_dim, kernel_size=1),
            nn.GroupNorm(1, input_dim),
            nn.PReLU(),
        )
        self.conv_s = nn.Conv1d(input_dim, 128, kernel_size=1)
        self.softmax = nn.Softmax(dim=1)
        self.linear_sigmoid = nn.Sequential(nn.Conv1d(128, 2, kernel_size=1))

    def forward(self, x1, xrf):
        x = torch.cat([x1, xrf], dim=-1).transpose(1, 2)
        x = self.block1(x)
        weights = self.softmax(self.conv_s(x))
        fused = weights * x1.transpose(1, 2)
        score = self.linear_sigmoid(weights)
        return score.transpose(1, 2), fused.transpose(1, 2)


class ConcatFsuion(nn.Module):
    def __init__(self, input_dim=208):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv1d(input_dim, 128, kernel_size=1),
            nn.GroupNorm(1, 128),
            nn.PReLU(),
        )

    def forward(self, x1, xrf):
        x = torch.cat([x1, xrf], dim=-1).transpose(1, 2)
        return self.block1(x).transpose(1, 2)