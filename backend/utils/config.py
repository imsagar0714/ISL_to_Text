from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


def _build_face_indices() -> tuple[int, ...]:
    values = {round(index * 467 / 139) for index in range(140)}
    return tuple(sorted(values))


@dataclass(slots=True)
class Settings:
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])
    sequence_length: int = 16
    feature_dim: int = 193
    padded_feature_dim: int = 196
    grid_size: int = 14
    smoothing_alpha: float = 0.65
    prediction_threshold: float = 0.45
    sentence_commit_threshold: float = 0.62
    sentence_stability_count: int = 3
    speech_cooldown_seconds: float = 1.5
    max_top_k: int = 3
    websocket_fps: int = 10
    cors_origins: list[str] = field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]
    )
    face_indices: tuple[int, ...] = field(default_factory=_build_face_indices)
    pose_indices: tuple[int, ...] = (0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24)

    @property
    def backend_dir(self) -> Path:
        return self.project_root / "backend"

    @property
    def model_dir(self) -> Path:
        return self.backend_dir / "model"

    @property
    def model_path(self) -> Path:
        return self.model_dir / "isl_cnn_lstm.pt"

    @property
    def holistic_task_path(self) -> Path:
        return self.model_dir / "holistic_landmarker.task"

    @property
    def labels_path(self) -> Path:
        return self.model_dir / "labels.json"

    @property
    def logs_dir(self) -> Path:
        return self.backend_dir / "logs"

    @property
    def speech_dir(self) -> Path:
        return self.backend_dir / "data" / "speech"

    def ensure_directories(self) -> None:
        for directory in (self.model_dir, self.logs_dir, self.speech_dir):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
