"""
Model definitions for the two learned classifiers in the VisionCtrl pipeline:

  StaticGestureMLP  — per-frame classification of the 10 static gestures
                      from the 53-d feature vector in features.py.
  DynamicGestureGRU — sequence classification of the 8 dynamic gestures
                      (swipes, wave, circles, push) over a rolling window
                      of `seq_len` frames of landmark features.

Kept framework-light (pure PyTorch, no Lightning/etc.) since these are
small nets trained on a modest self-collected dataset — a full training
framework would be overhead, not value, here.
"""
import torch
import torch.nn as nn

from src.features import FEATURE_VECTOR_SIZE


class StaticGestureMLP(nn.Module):
    def __init__(self, num_classes: int, input_dim: int = FEATURE_VECTOR_SIZE, hidden: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # logits — apply softmax outside for probabilities


class DynamicGestureGRU(nn.Module):
    """
    Input:  (batch, seq_len, feature_dim) sequence of per-frame feature
            vectors (same 53-d features as the static model, so the two
            models can share a feature-extraction cache at inference time).
    Output: logits over dynamic gesture classes.
    """

    def __init__(
        self,
        num_classes: int,
        input_dim: int = FEATURE_VECTOR_SIZE,
        hidden_size: int = 64,
        num_layers: int = 1,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Linear(out_dim, out_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(out_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h_n = self.gru(x)          # h_n: (num_layers*dirs, batch, hidden)
        last_hidden = h_n[-1]          # (batch, hidden) — final layer's hidden state
        return self.head(last_hidden)


def load_static_model(checkpoint_path: str, num_classes: int, device: str = "cpu") -> StaticGestureMLP:
    model = StaticGestureMLP(num_classes=num_classes)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def load_dynamic_model(checkpoint_path: str, num_classes: int, device: str = "cpu") -> DynamicGestureGRU:
    model = DynamicGestureGRU(num_classes=num_classes)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    return model
