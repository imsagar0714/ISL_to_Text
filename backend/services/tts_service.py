import base64
import time
from abc import ABC, abstractmethod
from io import BytesIO

from backend.utils.config import Settings


class BaseTTSService(ABC):
    provider_name = "base"

    def __init__(self, settings: Settings, logger) -> None:
        self.settings = settings
        self.logger = logger
        self.last_spoken_text = ""
        self.last_spoken_at = 0.0

    @abstractmethod
    def synthesize(self, text: str, force: bool = False) -> str | None:
        raise NotImplementedError


class GTTSService(BaseTTSService):
    provider_name = "gtts"

    def __init__(self, settings: Settings, logger) -> None:
        super().__init__(settings, logger)
        self.available = False
        self._gtts = None

        try:
            from gtts import gTTS

            self._gtts = gTTS
            self.available = True
        except ImportError:
            self.logger.warning("gTTS is not installed. Speech synthesis will be disabled.")

    def synthesize(self, text: str, force: bool = False) -> str | None:
        clean_text = text.strip()
        if not clean_text or not self.available:
            return None

        now = time.monotonic()
        if (
            not force
            and clean_text == self.last_spoken_text
            and now - self.last_spoken_at < self.settings.speech_cooldown_seconds
        ):
            return None

        try:
            buffer = BytesIO()
            tts = self._gtts(text=clean_text, lang="en", tld="co.in", slow=False)
            tts.write_to_fp(buffer)
            self.last_spoken_text = clean_text
            self.last_spoken_at = now
            return base64.b64encode(buffer.getvalue()).decode("utf-8")
        except Exception:
            self.logger.exception("gTTS synthesis failed")
            return None


class Tacotron2Service(BaseTTSService):
    provider_name = "tacotron2"

    def synthesize(self, text: str, force: bool = False) -> str | None:
        self.logger.info("Tacotron2 provider requested for text '%s' but not yet implemented", text)
        return None


def build_tts_service(settings: Settings, logger, provider: str = "gtts") -> BaseTTSService:
    provider_name = provider.lower()
    if provider_name == "tacotron2":
        return Tacotron2Service(settings=settings, logger=logger)
    return GTTSService(settings=settings, logger=logger)

