import numpy as np
import torch
from torch.utils.data import Dataset

from backend.model.preprocessing import normalize_vector, sequence_to_grid, temporal_smooth


class SyntheticISLDataset(Dataset):
    def __init__(
        self,
        labels: list[str],
        sequence_length: int = 16,
        feature_dim: int = 193,
        samples_per_class: int = 12,
        seed: int = 42,
    ) -> None:
        self.labels = labels
        self.sequence_length = sequence_length
        self.feature_dim = feature_dim
        self.samples_per_class = samples_per_class
        self.length = len(labels) * samples_per_class
        self.rng = np.random.default_rng(seed)
        self.base_prototypes = self._build_prototypes()
        self.motion_prototypes = self._build_prototypes(scale=0.15)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        class_index = index % len(self.labels)
        sequence = self._generate_sequence(class_index)
        grid = sequence_to_grid(sequence)
        return (
            torch.tensor(grid, dtype=torch.float32),
            torch.tensor(class_index, dtype=torch.long),
        )

    def _build_prototypes(self, scale: float = 1.0) -> np.ndarray:
        prototypes = self.rng.normal(
            loc=0.0,
            scale=scale,
            size=(len(self.labels), self.feature_dim),
        ).astype(np.float32)

        trend = np.linspace(-1.0, 1.0, self.feature_dim, dtype=np.float32)
        for class_index in range(len(self.labels)):
            prototypes[class_index] += trend * ((class_index % 7) * 0.03)
        return prototypes

    def _generate_sequence(self, class_index: int) -> np.ndarray:
        frames = []
        phase_shift = class_index * 0.07
        amplitude = 0.05 + (class_index % 11) * 0.01

        for frame_index in range(self.sequence_length):
            phase = (frame_index / self.sequence_length) * (2 * np.pi)
            temporal_wave = np.sin(phase + phase_shift) * self.motion_prototypes[class_index]
            harmonic = np.cos((phase * 2) + phase_shift) * (self.motion_prototypes[class_index] * 0.5)
            noise = self.rng.normal(0.0, 0.03, self.feature_dim).astype(np.float32)
            frame = self.base_prototypes[class_index] + amplitude * (temporal_wave + harmonic) + noise
            frames.append(normalize_vector(frame))

        sequence = np.stack(frames).astype(np.float32)
        return temporal_smooth(sequence, alpha=0.55)

