"""Deep temporal architectures for Limit Order Book (LOB) mid-price prediction."""

from __future__ import annotations

import torch
import torch.nn as nn


class DeepLOBGRU(nn.Module):
    """
    DeepLOB-GRU hybrid spatio-temporal network.

    Architecture:
        1. 2D CNN stem over `(time, feature)` extracting local cross-feature microstructure patterns.
        2. Multi-scale Inception branches (`3x1`, `5x1`, `MaxPool+1x1`) capturing multi-horizon dynamics.
        3. Feature-axis average pooling into per-tick embeddings `(B, T, C)`.
        4. Recurrent GRU encoder modeling sequential order-flow evolution.
        5. LayerNorm + GELU MLP classification head outputting `[down, hold, up]` logits.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int = 3,
        conv_channels: int = 32,
        gru_hidden: int = 64,
        gru_layers: int = 1,
        dropout: float = 0.2,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.bidirectional = bidirectional

        self.stem = nn.Sequential(
            nn.Conv2d(1, conv_channels, kernel_size=(1, 3), padding=(0, 1)),
            nn.BatchNorm2d(conv_channels),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(conv_channels, conv_channels, kernel_size=(3, 1), padding=(1, 0)),
            nn.BatchNorm2d(conv_channels),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(conv_channels, conv_channels, kernel_size=(3, 1), padding=(1, 0)),
            nn.BatchNorm2d(conv_channels),
            nn.LeakyReLU(0.01, inplace=True),
        )

        self.inception_3 = nn.Sequential(
            nn.Conv2d(conv_channels, conv_channels, kernel_size=(1, 1)),
            nn.BatchNorm2d(conv_channels),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(conv_channels, conv_channels // 2, kernel_size=(3, 1), padding=(1, 0)),
            nn.BatchNorm2d(conv_channels // 2),
            nn.LeakyReLU(0.01, inplace=True),
        )

        self.inception_5 = nn.Sequential(
            nn.Conv2d(conv_channels, conv_channels, kernel_size=(1, 1)),
            nn.BatchNorm2d(conv_channels),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(conv_channels, conv_channels // 2, kernel_size=(5, 1), padding=(2, 0)),
            nn.BatchNorm2d(conv_channels // 2),
            nn.LeakyReLU(0.01, inplace=True),
        )

        self.inception_pool = nn.Sequential(
            nn.MaxPool2d(kernel_size=(3, 1), stride=(1, 1), padding=(1, 0)),
            nn.Conv2d(conv_channels, conv_channels // 2, kernel_size=(1, 1)),
            nn.BatchNorm2d(conv_channels // 2),
            nn.LeakyReLU(0.01, inplace=True),
        )

        inc_channels = (conv_channels // 2) * 3

        self.gru = nn.GRU(
            input_size=inc_channels,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        out_dim = gru_hidden * (2 if bidirectional else 1)

        self.head = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)  # (B, 1, T, F)
        x = self.stem(x)
        x = torch.cat(
            [self.inception_3(x), self.inception_5(x), self.inception_pool(x)],
            dim=1,
        )  # (B, C, T, F)
        x = x.mean(dim=-1).transpose(1, 2)  # (B, T, C)
        _, h = self.gru(x)
        feat = torch.cat([h[-2], h[-1]], dim=-1) if self.bidirectional else h[-1]
        return self.head(feat)


class Chomp1d(nn.Module):
    """Truncate right-side padding to guarantee strict causal convolution."""

    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, : -self.chomp_size].contiguous()


class TCNBlock(nn.Module):
    """Residual dilated causal 1D convolution block."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class TCNLOB(nn.Module):
    """
    Dilated Causal Temporal Convolutional Network with optional attention pooling.
    Receptive field with 5 levels (dilations 1, 2, 4, 8, 16) and kernel_size=3 covers >100 ticks.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int = 3,
        hidden_dim: int = 96,
        levels: int = 5,
        kernel_size: int = 3,
        dropout: float = 0.2,
        use_attention_pool: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.use_attention_pool = use_attention_pool

        self.input_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.tcn = nn.Sequential(
            *[
                TCNBlock(
                    channels=hidden_dim,
                    kernel_size=kernel_size,
                    dilation=2**i,
                    dropout=dropout,
                )
                for i in range(levels)
            ]
        )

        if use_attention_pool:
            self.attn_pool = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.Tanh(),
                nn.Linear(hidden_dim // 2, 1),
            )

        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x).transpose(1, 2)  # (B, H, T)
        x = self.tcn(x).transpose(1, 2)         # (B, T, H)

        if self.use_attention_pool:
            score = self.attn_pool(x).squeeze(-1)
            weight = torch.softmax(score, dim=1).unsqueeze(-1)
            feat = (x * weight).sum(dim=1)
        else:
            feat = x[:, -1]

        return self.head(feat)


def build_model(model_name: str, input_dim: int, num_classes: int = 3, **kwargs) -> nn.Module:
    """Factory function instantiating DeepLOB-GRU or TCN-LOB from checkpoint metadata."""
    if model_name == "deeplob_gru":
        allowed = {"conv_channels", "gru_hidden", "gru_layers", "dropout", "bidirectional"}
        params = {k: v for k, v in kwargs.items() if k in allowed}
        return DeepLOBGRU(input_dim=input_dim, num_classes=num_classes, **params)

    if model_name == "tcn_lob":
        allowed = {"hidden_dim", "levels", "kernel_size", "dropout", "use_attention_pool"}
        params = {k: v for k, v in kwargs.items() if k in allowed}
        return TCNLOB(input_dim=input_dim, num_classes=num_classes, **params)

    raise ValueError(f"Unknown model architecture: {model_name!r}")
