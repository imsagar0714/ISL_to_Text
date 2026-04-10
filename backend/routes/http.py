from typing import List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.model.vocabulary import get_default_labels
from backend.services.realtime_pipeline import ISLRealtimePipeline
from backend.services.tts_service import build_tts_service
from backend.utils.config import get_settings
from backend.utils.logging import get_logger

router = APIRouter()
settings = get_settings()
logger = get_logger()
tts_service = build_tts_service(settings=settings, logger=logger)


class PredictionRequest(BaseModel):
    frames: List[str] = Field(..., min_length=1, max_length=32)


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=400)


@router.get("/health")
async def health() -> dict:
    model_available = settings.model_path.exists()
    return {
        "status": "healthy",
        "model_available": model_available,
        "labels_available": settings.labels_path.exists(),
        "sequence_length": settings.sequence_length,
        "feature_dimension": settings.feature_dim,
        "label_count": len(get_default_labels()),
    }


@router.post("/predict")
async def predict(request: PredictionRequest) -> dict:
    pipeline = ISLRealtimePipeline(enable_tts=False)
    try:
        response = {}
        for frame_data in request.frames:
            response = pipeline.process_data_url(frame_data)
        return response
    except ValueError as exc:
        logger.exception("Prediction request failed")
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        pipeline.close()


@router.post("/tts")
async def synthesize(request: TTSRequest) -> dict:
    audio_base64 = tts_service.synthesize(request.text, force=True)
    if not audio_base64:
        raise HTTPException(
            status_code=503,
            detail="TTS synthesis unavailable. Ensure gTTS is installed and network access is available.",
        )

    return {
        "text": request.text,
        "audio_base64": audio_base64,
        "mime_type": "audio/mpeg",
        "provider": tts_service.provider_name,
    }

