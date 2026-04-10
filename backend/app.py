from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.model.vocabulary import ensure_labels_file
from backend.routes.http import router as http_router
from backend.routes.ws import router as ws_router
from backend.utils.config import get_settings
from backend.utils.logging import configure_logging

settings = get_settings()
logger = configure_logging(settings)


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings.ensure_directories()
    ensure_labels_file(settings.labels_path)
    logger.info("ISL backend initialized")
    yield
    logger.info("ISL backend shutdown complete")


app = FastAPI(
    title="Real-Time ISL to Text and Speech",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(http_router, prefix="/api")
app.include_router(ws_router)


@app.get("/")
async def root() -> dict:
    return {
        "service": "real-time-isl-text-speech",
        "status": "ok",
        "docs": "/docs",
    }

