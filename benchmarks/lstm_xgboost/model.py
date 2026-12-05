from __future__ import annotations

import torch
import torch.nn as nn


class LSTMClassification(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        num_classes: int,
        bidirectional: bool = False,
        pooling: str = 'last',
    ) -> None:
        super().__init__()
        self.pooling = pooling
        self.bidirectional = bidirectional
        self.hidden_dim = hidden_dim
        effective_dropout = float(dropout) if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=effective_dropout,
            bidirectional=bidirectional,
        )
        output_dim = hidden_dim * (2 if bidirectional else 1)
        self.classifier = nn.Linear(output_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = x.squeeze(1)
        if x.dim() != 3:
            raise ValueError(f'Expected input with 3 or 4 dims, got shape={tuple(x.shape)}')

        output, (hidden, _) = self.lstm(x)
        if self.pooling == 'mean':
            pooled = output.mean(dim=1)
        elif self.pooling == 'hidden':
            if self.bidirectional:
                pooled = torch.cat([hidden[-2], hidden[-1]], dim=1)
            else:
                pooled = hidden[-1]
        else:
            pooled = output[:, -1, :]
        return pooled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self.extract_features(x)
        return self.classifier(pooled)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x)
        return torch.argmax(logits, dim=-1)
