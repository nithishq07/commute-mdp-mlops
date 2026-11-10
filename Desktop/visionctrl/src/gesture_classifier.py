"""
Unified static-gesture classification interface.

Tries the trained MLP checkpoint first; if none is present (e.g. you
haven't collected/trained on your data yet), transparently falls back to
the geometric rule-based classifier so the rest of the system (pointer
control, actions, UI) is runnable and demo-able from day one.
"""
import os
from typing import Optional, Tuple

import numpy as np

from src import config as cfg
from src.features import build_feature_vector
from src.rule_classifier import classify_static_rule_based

try:
    import torch
    import torch.nn.functional as F
    from src.models import StaticGestureMLP
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


class StaticGestureClassifier:
    def __init__(self, model_dir: str = "models", device: str = "cpu"):
        self.device = device
        self.classes = cfg.STATIC_GESTURES
        self._model = None
        checkpoint_path = os.path.join(model_dir, "static_gesture_mlp.pt")

        if _TORCH_AVAILABLE and os.path.exists(checkpoint_path):
            try:
                self._model = StaticGestureMLP(num_classes=len(self.classes))
                state = torch.load(checkpoint_path, map_location=device)
                self._model.load_state_dict(state)
                self._model.to(device).eval()
            except Exception as e:
                print(f"[Warning] Could not load static gesture checkpoint ({checkpoint_path}): {e}")
                print("Falling back to rule-based static gesture classifier.")
                self._model = None

    @property
    def using_trained_model(self) -> bool:
        return self._model is not None

    def classify(self, landmarks_raw: np.ndarray, feat: Optional[np.ndarray] = None) -> Tuple[str, float]:
        """Returns (gesture_label, confidence in [0,1])."""
        if self._model is not None:
            if feat is None:
                feat = build_feature_vector(landmarks_raw)
            with torch.inference_mode():
                x = torch.from_numpy(feat).unsqueeze(0).to(self.device)
                logits = self._model(x)
                probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            idx = int(np.argmax(probs))
            return self.classes[idx], float(probs[idx])

        return classify_static_rule_based(landmarks_raw)
