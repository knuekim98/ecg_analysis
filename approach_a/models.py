"""Record-level classifiers sharing one beat encoder and one training API."""
import torch
from torch import nn

from baseline.cnn_model import ECGCNN
from .attention_pooling import GatedBeatPooling

ATTENTION_NAMES = ("beat-attention-jitter", "beat-class-attention-jitter")
MODEL_NAMES = ("global-cnn", "beat-mean", "fusion-mean", "fusion-uniform",
               "beat-transformer", "fusion-transformer", "beat-transformer-no-rr", "beat-mean-jitter") + ATTENTION_NAMES


class BeatEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(12, 32, 7, padding=3), nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, 64, 5, stride=2, padding=2), nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, 64, 5, stride=2, padding=2), nn.BatchNorm1d(64), nn.GELU(),
            nn.Flatten(), nn.Linear(64 * 20, 128), nn.GELU(),
        )

    def forward(self, beats, mask):
        encoded = beats.new_zeros((*mask.shape, 128))
        if mask.any():
            # Padding must not enter BatchNorm statistics, even during training.
            encoded[mask] = self.features(beats[mask])
        return encoded


class BeatBranch(nn.Module):
    def __init__(self, temporal=False):
        super().__init__()
        self.encoder = BeatEncoder()
        self.temporal = temporal
        if temporal:
            self.timing = nn.Sequential(nn.Linear(5, 128), nn.GELU(), nn.Linear(128, 128))
            block = nn.TransformerEncoderLayer(128, 4, 256, dropout=.2,
                                               batch_first=True, norm_first=True)
            self.context = nn.TransformerEncoder(block, num_layers=2)

    def forward(self, beats, timing, mask):
        encoded = self.encoder(beats, mask)
        present = mask.any(dim=1)
        if self.temporal and present.any():
            # Exclude all-masked rows entirely: attention over them can produce NaNs.
            contextual = encoded.new_zeros(encoded.shape)
            contextual[present] = self.context(encoded[present] + self.timing(timing[present]),
                                                 src_key_padding_mask=~mask[present])
            encoded = contextual
        pooled = (encoded * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        return pooled, present


class ApproachAModel(nn.Module):
    def __init__(self, name, num_classes=5):
        super().__init__()
        if name not in MODEL_NAMES:
            raise ValueError(f"Unknown model: {name}")
        self.name = name
        if name == "global-cnn":
            self.global_model = ECGCNN(num_classes)
            return
        self.local = BeatBranch(temporal="transformer" in name)
        self.no_rr = name.endswith("-no-rr")
        self.fusion = name.startswith("fusion")
        if self.fusion:
            self.global_encoder = ECGCNN(num_classes).features
            self.head = nn.Sequential(nn.Linear(257, 128), nn.GELU(), nn.Dropout(.2),
                                      nn.Linear(128, num_classes))
        else:
            self.missing = nn.Parameter(torch.zeros(128))
            self.head = nn.Linear(128, num_classes)
        self.attention = None
        if name in ATTENTION_NAMES:
            self.attention = GatedBeatPooling(num_classes if name == "beat-class-attention-jitter" else 1)

    def attention_features(self, batch):
        mask = batch["beat_mask"]
        encoded = self.local.encoder(batch["beats"], mask)
        pooled, _ = self.attention(encoded, mask)
        return torch.where(mask.any(dim=1)[:, None, None], pooled, self.missing[None, None, :])

    def forward(self, batch):
        if self.name == "global-cnn":
            return self.global_model(batch["signal"])
        if self.attention is not None:
            pooled = self.attention_features(batch)
            # One shared representation or one representation per diagnostic class.
            return (pooled * self.head.weight[None, :, :]).sum(dim=-1) + self.head.bias
        timing = batch["timing"]
        if self.no_rr:
            # Matched parameter count/init; remove explicit RR and its presence flags only.
            timing = timing * timing.new_tensor([0, 0, 1, 0, 0])
        local, present = self.local(batch["beats"], timing, batch["beat_mask"])
        if self.fusion:
            global_features = self.global_encoder(batch["signal"])
            return self.head(torch.cat([global_features, local, present[:, None].to(local.dtype)], dim=1))
        local = torch.where(present[:, None], local, self.missing[None, :])
        return self.head(local)
