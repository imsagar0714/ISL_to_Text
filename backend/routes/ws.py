from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.services.realtime_pipeline import ISLRealtimePipeline
from backend.utils.logging import get_logger

router = APIRouter()
logger = get_logger()


@router.websocket("/ws/stream")
async def stream_predictions(websocket: WebSocket) -> None:
    await websocket.accept()
    pipeline = ISLRealtimePipeline()

    await websocket.send_json(
        {
            "type": "ready",
            "message": "WebSocket connection established",
            "sequence_length": pipeline.settings.sequence_length,
            "feature_dimension": pipeline.settings.feature_dim,
        }
    )

    try:
        while True:
            payload = await websocket.receive_json()
            message_type = payload.get("type", "frame")

            if message_type == "ping":
                await websocket.send_json({"type": "pong"})
                continue

            if message_type == "reset":
                pipeline.reset()
                await websocket.send_json({"type": "reset", "message": "Pipeline state cleared"})
                continue

            if message_type != "frame":
                await websocket.send_json(
                    {
                        "type": "error",
                        "message": f"Unsupported message type: {message_type}",
                    }
                )
                continue

            response = pipeline.process_data_url(payload.get("frame", ""))
            await websocket.send_json({"type": "prediction", **response})
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception:
        logger.exception("Unexpected websocket error")
        await websocket.close(code=1011)
    finally:
        pipeline.close()
