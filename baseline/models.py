"""Small PTB-XL baseline models: CNN, convolutional autoencoder, Transformer."""
import torch
from torch import nn


class ECGCNN(nn.Module):
    def __init__(self, num_classes: int, in_channels: int = 12):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, 7, stride=2, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, stride=2, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, stride=2, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x))  # logits for multi-label BCE


class ECGAutoencoder(nn.Module):
    def __init__(self, in_channels: int = 12):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 16, 7, 2, 3), nn.ReLU(),
            nn.Conv1d(16, 32, 5, 2, 2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 5, 2, 2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 16, 5, 2, 2), nn.BatchNorm1d(16), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(16, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose1d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose1d(32, 16, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose1d(16, in_channels, 4, 2, 1),
        )

    def forward(self, x):
        reconstruction = self.decoder(self.encoder(x))
        return reconstruction[..., :x.shape[-1]]


class ECGTransformerLegacy(nn.Module):
    """Former patch-embedding Transformer, kept for reproducible comparisons."""
    def __init__(self, num_classes: int, in_channels: int = 12, d_model: int = 128,
                 nhead: int = 4, layers: int = 2, max_tokens: int = 256,
                 dropout: float = 0.25):
        super().__init__()
        self.patch = nn.Conv1d(in_channels, d_model, kernel_size=20, stride=20)
        self.position = nn.Parameter(torch.zeros(1, max_tokens, d_model))
        block = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=d_model * 2,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, num_layers=layers)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        tokens = self.patch(x).transpose(1, 2)
        tokens = tokens + self.position[:, :tokens.shape[1]]
        return self.head(self.encoder(tokens).mean(dim=1))


class ECGTransformer(nn.Module):
    def __init__(self, num_classes: int, in_channels: int = 12, d_model: int = 128,
                 nhead: int = 4, layers: int = 2, max_tokens: int = 512,
                 dropout: float = 0.25):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 32, 7, stride=2, padding=3), nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, 64, 5, stride=2, padding=2), nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, 96, 5, stride=2, padding=2), nn.BatchNorm1d(96), nn.GELU(),
            nn.Conv1d(96, d_model, 3, stride=2, padding=1), nn.BatchNorm1d(d_model), nn.GELU(),
        )
        self.position = nn.Parameter(torch.zeros(1, max_tokens, d_model))
        block = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=d_model * 2,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, num_layers=layers)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        tokens = self.stem(x).transpose(1, 2)
        tokens = tokens + self.position[:, :tokens.shape[1]]
        return self.head(self.encoder(tokens).mean(dim=1))
