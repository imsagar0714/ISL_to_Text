from dataclasses import dataclass

import cv2
import numpy as np

from backend.model.preprocessing import normalize_vector
from backend.utils.config import get_settings
from backend.utils.logging import get_logger


@dataclass(slots=True)
class ExtractionResult:
    feature_vector: np.ndarray
    metadata: dict


class HolisticFeatureExtractor:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.logger = get_logger()
        self.available = False
        self._holistic = None
        self._runtime = "disabled"

        try:
            import mediapipe as mp

            if hasattr(mp, "solutions"):
                self._holistic = mp.solutions.holistic.Holistic(
                    static_image_mode=False,
                    model_complexity=1,
                    smooth_landmarks=True,
                    refine_face_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                self.available = True
                self._runtime = "legacy-solutions"
            elif hasattr(mp, "tasks") and self.settings.holistic_task_path.exists():
                self._holistic = mp.tasks.vision.HolisticLandmarker.create_from_model_path(
                    str(self.settings.holistic_task_path)
                )
                self.available = True
                self._runtime = "tasks-holistic"
            else:
                self.logger.warning(
                    "MediaPipe is installed but no supported landmark runtime is available. "
                    "Expected either mp.solutions or a local Holistic task file at %s.",
                    self.settings.holistic_task_path,
                )
        except ImportError:
            self.logger.warning(
                "MediaPipe is not installed. The backend will emit zeroed features until dependencies are installed."
            )

    def close(self) -> None:
        if self._holistic is not None:
            self._holistic.close()

    def extract(self, frame_bgr: np.ndarray) -> ExtractionResult:
        if not self.available:
            return ExtractionResult(
                feature_vector=np.zeros(self.settings.feature_dim, dtype=np.float32),
                metadata={
                    "mediapipe_available": False,
                    "hands_detected": 0,
                    "face_detected": False,
                    "pose_detected": False,
                },
            )

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._process(frame_rgb)

        left_hand = self._extract_hand(results["left_hand_landmarks"])
        right_hand = self._extract_hand(results["right_hand_landmarks"])
        face_points = self._extract_face(results["face_landmarks"])
        pose_points = self._extract_pose(results["pose_landmarks"])

        hand_features = np.concatenate([left_hand.reshape(-1), right_hand.reshape(-1)]).astype(np.float32)
        face_features = self._summarize_face(face_points)
        pose_features = self._normalize_pose(pose_points)[:, :2].reshape(-1).astype(np.float32)

        # The full landmark set is extracted first, then compressed into a compact
        # 193-value descriptor that stays lightweight enough for realtime inference.
        combined = np.concatenate([hand_features, face_features, pose_features]).astype(np.float32)
        feature_vector = normalize_vector(combined)

        return ExtractionResult(
            feature_vector=feature_vector,
            metadata={
                "mediapipe_available": True,
                "runtime": self._runtime,
                "hands_detected": int(results["left_hand_landmarks"] is not None)
                + int(results["right_hand_landmarks"] is not None),
                "face_detected": results["face_landmarks"] is not None,
                "pose_detected": results["pose_landmarks"] is not None,
            },
        )

    def _process(self, frame_rgb: np.ndarray) -> dict:
        if self._runtime == "legacy-solutions":
            results = self._holistic.process(frame_rgb)
            return {
                "face_landmarks": results.face_landmarks,
                "pose_landmarks": results.pose_landmarks,
                "left_hand_landmarks": results.left_hand_landmarks,
                "right_hand_landmarks": results.right_hand_landmarks,
            }

        mp_image = self._build_mp_image(frame_rgb)
        result = self._holistic.detect(mp_image)
        return {
            "face_landmarks": result.face_landmarks or None,
            "pose_landmarks": result.pose_landmarks or None,
            "left_hand_landmarks": result.left_hand_landmarks or None,
            "right_hand_landmarks": result.right_hand_landmarks or None,
        }

    def _build_mp_image(self, frame_rgb: np.ndarray):
        import mediapipe as mp

        return mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

    def _extract_hand(self, landmarks) -> np.ndarray:
        if landmarks is None:
            return np.zeros((21, 3), dtype=np.float32)

        points = self._landmarks_to_array(landmarks)
        wrist = points[0]
        points = points - wrist
        scale = float(np.max(np.linalg.norm(points[:, :2], axis=1)))
        if scale < 1e-6:
            scale = 1.0
        return points / scale

    def _extract_face(self, landmarks) -> np.ndarray:
        if landmarks is None:
            return np.zeros((len(self.settings.face_indices), 3), dtype=np.float32)

        selected = []
        source = self._landmarks_to_sequence(landmarks)
        for index in self.settings.face_indices:
            point = source[index]
            selected.append((point.x, point.y, point.z))
        return np.asarray(selected, dtype=np.float32)

    def _extract_pose(self, landmarks) -> np.ndarray:
        if landmarks is None:
            return np.zeros((len(self.settings.pose_indices), 3), dtype=np.float32)

        selected = []
        source = self._landmarks_to_sequence(landmarks)
        for index in self.settings.pose_indices:
            point = source[index]
            selected.append((point.x, point.y, point.z))
        return np.asarray(selected, dtype=np.float32)

    def _landmarks_to_array(self, landmarks) -> np.ndarray:
        source = self._landmarks_to_sequence(landmarks)
        return np.asarray([[lm.x, lm.y, lm.z] for lm in source], dtype=np.float32)

    def _landmarks_to_sequence(self, landmarks):
        return landmarks.landmark if hasattr(landmarks, "landmark") else landmarks

    def _normalize_pose(self, pose_points: np.ndarray) -> np.ndarray:
        if not np.any(pose_points):
            return pose_points.astype(np.float32)

        left_shoulder = pose_points[self.settings.pose_indices.index(11)]
        right_shoulder = pose_points[self.settings.pose_indices.index(12)]
        anchor = (left_shoulder + right_shoulder) / 2.0
        scale = float(np.linalg.norm(left_shoulder[:2] - right_shoulder[:2]))
        if scale < 1e-6:
            scale = float(np.max(np.linalg.norm(pose_points[:, :2] - anchor[:2], axis=1)))
        if scale < 1e-6:
            scale = 1.0

        return (pose_points - anchor) / scale

    def _summarize_face(self, face_points: np.ndarray) -> np.ndarray:
        if not np.any(face_points):
            return np.zeros(45, dtype=np.float32)

        centroid = np.mean(face_points, axis=0)
        centered = face_points - centroid
        scale = float(np.max(np.linalg.norm(centered[:, :2], axis=1)))
        if scale < 1e-6:
            scale = 1.0
        normalized = centered / scale

        # Bucketed centroids preserve coarse facial motion without pushing the
        # per-frame feature vector far beyond the target dimension.
        buckets = np.array_split(normalized[:, :2], 15)
        centroids = np.concatenate([bucket.mean(axis=0) for bucket in buckets]).astype(np.float32)

        spread = np.asarray(
            [
                normalized[:, 0].std(),
                normalized[:, 1].std(),
                normalized[:, 2].std(),
                normalized[:, 0].min(),
                normalized[:, 0].max(),
                normalized[:, 1].min(),
                normalized[:, 1].max(),
                normalized[:, 2].min(),
                normalized[:, 2].max(),
            ],
            dtype=np.float32,
        )

        pair_indices = ((0, 4), (2, 7), (5, 9), (3, 11), (10, 13), (1, 14))
        centroid_points = centroids.reshape(15, 2)
        distances = np.asarray(
            [np.linalg.norm(centroid_points[a] - centroid_points[b]) for a, b in pair_indices],
            dtype=np.float32,
        )

        return np.concatenate([centroids, spread, distances]).astype(np.float32)
