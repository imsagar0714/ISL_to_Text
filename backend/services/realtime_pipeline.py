import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

from backend.services.grammar_service import GrammarService
from backend.services.inference_service import InferenceService
from backend.services.sentence_builder import SentenceBuilder
from backend.services.tts_service import build_tts_service
from backend.utils.config import get_settings
from backend.utils.feature_extractor import HolisticFeatureExtractor
from backend.utils.frame_utils import decode_data_url_to_bgr
from backend.utils.logging import get_logger


class ISLRealtimePipeline:
    def __init__(self, enable_tts: bool = True) -> None:
        self.settings = get_settings()
        self.logger = get_logger()
        self.enable_tts = enable_tts
        self.extractor = HolisticFeatureExtractor()
        self.inference_service = InferenceService()
        self.sentence_builder = SentenceBuilder()
        self.grammar_service = GrammarService()
        self.tts_service = build_tts_service(self.settings, self.logger) if enable_tts else None
        self.sequence_buffer: deque[np.ndarray] = deque(maxlen=self.settings.sequence_length)
        self.tts_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-worker")
        self.pending_audio_future: Future | None = None
        self.last_audio_text = ""

    def reset(self) -> None:
        self.sequence_buffer.clear()
        self.sentence_builder.reset()
        self.pending_audio_future = None
        self.last_audio_text = ""

    def close(self) -> None:
        self.extractor.close()
        self.tts_executor.shutdown(wait=False, cancel_futures=True)

    def process_data_url(self, data_url: str) -> dict:
        started_at = time.perf_counter()
        frame = decode_data_url_to_bgr(data_url)
        extraction = self.extractor.extract(frame)
        self.sequence_buffer.append(extraction.feature_vector)

        audio_base64 = self._collect_ready_audio()
        current_sentence_state = self.sentence_builder.snapshot(committed=False, speak_requested=False)

        if len(self.sequence_buffer) < self.settings.sequence_length:
            return {
                "prediction": None,
                "confidence": 0.0,
                "top_k": [],
                "sentence": current_sentence_state["sentence"],
                "tokens": current_sentence_state["tokens"],
                "audio_base64": audio_base64,
                "latency_ms": round((time.perf_counter() - started_at) * 1000, 2),
                "window_fill": len(self.sequence_buffer),
                "window_target": self.settings.sequence_length,
                "status": "collecting-context",
                "mode": "warming-up",
                "detections": extraction.metadata,
            }

        # The classifier always sees a fixed-length temporal window to stabilize
        # predictions and to give the LSTM enough motion context.
        sequence = np.stack(self.sequence_buffer).astype(np.float32)
        prediction = self.inference_service.predict(sequence)
        sentence_state = self.sentence_builder.update(prediction["label"], prediction["confidence"])

        if self.enable_tts and self.tts_service is not None:
            should_speak = sentence_state["committed"] or sentence_state["speak_requested"]
            sentence_text = sentence_state["sentence"]
            if should_speak and sentence_text and sentence_text != self.last_audio_text and self.pending_audio_future is None:
                self.pending_audio_future = self.tts_executor.submit(self.tts_service.synthesize, sentence_text)
                self.last_audio_text = sentence_text
            audio_base64 = audio_base64 or self._collect_ready_audio()

        return {
            "prediction": prediction["display_label"],
            "raw_label": prediction["label"],
            "confidence": round(prediction["confidence"], 4),
            "top_k": prediction["top_k"],
            "sentence": sentence_state["sentence"],
            "tokens": sentence_state["tokens"],
            "audio_base64": audio_base64,
            "latency_ms": round((time.perf_counter() - started_at) * 1000, 2),
            "window_fill": len(self.sequence_buffer),
            "window_target": self.settings.sequence_length,
            "status": "predicting",
            "mode": prediction["mode"],
            "detections": extraction.metadata,
        }

    def _collect_ready_audio(self) -> str | None:
        if self.pending_audio_future is None:
            return None

        if not self.pending_audio_future.done():
            return None

        try:
            return self.pending_audio_future.result()
        finally:
            self.pending_audio_future = None
