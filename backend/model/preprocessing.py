import numpy as np


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    mean = float(vector.mean())
    std = float(vector.std())
    if std < 1e-6:
        std = 1.0
    return ((vector - mean) / std).astype(np.float32)


def temporal_smooth(sequence: np.ndarray, alpha: float = 0.65) -> np.ndarray:
    smoothed = np.zeros_like(sequence, dtype=np.float32)
    smoothed[0] = sequence[0]

    for index in range(1, len(sequence)):
        smoothed[index] = alpha * smoothed[index - 1] + (1.0 - alpha) * sequence[index]

    return smoothed


def sequence_to_grid(sequence: np.ndarray, grid_size: int = 14) -> np.ndarray:
    target_size = grid_size * grid_size
    feature_dim = sequence.shape[1]
    if feature_dim > target_size:
        raise ValueError(f"Feature dimension {feature_dim} exceeds grid capacity {target_size}")

    pad_width = target_size - feature_dim
    padded = np.pad(sequence, ((0, 0), (0, pad_width)), mode="constant")
    return padded.reshape(sequence.shape[0], 1, grid_size, grid_size).astype(np.float32)

