import json
from pathlib import Path

import numpy as np

from backend.model.preprocessing import sequence_to_grid, temporal_smooth
from backend.model.vocabulary import ensure_labels_file, get_default_labels
from backend.utils.config import get_settings
from backend.utils.logging import get_logger


class InferenceService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.logger = get_logger()
        self.labels = self._load_labels()
        self.model = None
        self.torch = None
        self.device = "cpu"
        self.demo_labels = [
            "HELLO",
            "THANK_YOU",
            "PLEASE",
            "HELP",
            "WATER",
            "YES",
            "NO",
            "GOOD",
            "STOP",
            "COME",
        ]
        self._load_model()

    def predict(self, sequence: np.ndarray) -> dict:
        smoothed = temporal_smooth(sequence, alpha=self.settings.smoothing_alpha)

        if self.model is not None and self.torch is not None:
            grid = sequence_to_grid(smoothed, grid_size=self.settings.grid_size)
            tensor = self.torch.tensor(grid, dtype=self.torch.float32, device=self.device).unsqueeze(0)

            with self.torch.no_grad():
                logits = self.model(tensor)
                probabilities = self.torch.softmax(logits, dim=1).cpu().numpy()[0]

            top_indices = np.argsort(probabilities)[::-1][: self.settings.max_top_k]
            label_index = int(top_indices[0])
            confidence = float(probabilities[label_index])
            return {
                "label": self.labels[label_index],
                "display_label": self.labels[label_index].replace("_", " ").title(),
                "confidence": confidence,
                "top_k": [
                    {
                        "label": self.labels[index],
                        "confidence": float(probabilities[index]),
                    }
                    for index in top_indices
                ],
                "mode": "trained-model",
            }

        return self._fallback_predict(smoothed)

    def _load_labels(self) -> list[str]:
        ensure_labels_file(self.settings.labels_path)

        if not self.settings.labels_path.exists():
            return get_default_labels()

        with self.settings.labels_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def _load_model(self) -> None:
        model_path = Path(self.settings.model_path)
        if not model_path.exists():
            self.logger.warning("Model checkpoint not found at %s. Using fallback demo predictions.", model_path)
            return

        try:
            import torch

            from backend.model.network import CNNLSTMClassifier

            checkpoint = torch.load(model_path, map_location="cpu")
            self.torch = torch
            self.device = "cpu"
            self.model = CNNLSTMClassifier(
                num_classes=len(self.labels),
                grid_size=self.settings.grid_size,
            )
            self.model.load_state_dict(checkpoint["state_dict"])
            self.model.eval()
            self.logger.info("Loaded trained model from %s", model_path)
        except Exception:
            self.logger.exception("Failed to load model checkpoint. Falling back to demo predictions.")
            self.model = None
            self.torch = None

    def _fallback_predict(self, sequence: np.ndarray) -> dict:
        motion = float(np.abs(np.diff(sequence, axis=0)).mean()) if len(sequence) > 1 else 0.0
        energy = float(np.abs(sequence).mean())
        index = int(abs((energy * 1000) + (motion * 10000))) % len(self.demo_labels)
        confidence = max(0.35, min(0.78, 0.45 + motion * 5.0))
        label = self.demo_labels[index]

        return {
            "label": label,
            "display_label": label.replace("_", " ").title(),
            "confidence": confidence,
            "top_k": [
                {"label": label, "confidence": confidence},
                {
                    "label": self.demo_labels[(index + 1) % len(self.demo_labels)],
                    "confidence": max(0.2, confidence - 0.1),
                },
                {
                    "label": self.demo_labels[(index + 2) % len(self.demo_labels)],
                    "confidence": max(0.15, confidence - 0.15),
                },
            ],
            "mode": "fallback-demo",
        }

