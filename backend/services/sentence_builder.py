import time
from dataclasses import dataclass, field

from backend.services.grammar_service import GrammarService
from backend.utils.config import get_settings


@dataclass
class SentenceState:
    tokens: list[str] = field(default_factory=list)
    sentence: str = ""
    candidate_label: str | None = None
    candidate_count: int = 0
    last_committed_label: str | None = None
    last_commit_at: float = 0.0


class SentenceBuilder:
    CONTROL_TOKENS = {"SPACE", "DELETE", "CLEAR", "SPEAK"}

    def __init__(self) -> None:
        self.settings = get_settings()
        self.grammar = GrammarService()
        self.state = SentenceState()

    def reset(self) -> None:
        self.state = SentenceState()

    def update(self, label: str, confidence: float) -> dict:
        committed = False
        speak_requested = False

        if confidence < self.settings.sentence_commit_threshold:
            self.state.candidate_label = None
            self.state.candidate_count = 0
            return self.snapshot(committed=committed, speak_requested=speak_requested)

        if label == self.state.candidate_label:
            self.state.candidate_count += 1
        else:
            self.state.candidate_label = label
            self.state.candidate_count = 1

        if self.state.candidate_count >= self.settings.sentence_stability_count:
            committed = self._commit_label(label)
            speak_requested = label == "SPEAK"
            self.state.candidate_count = 0
            self.state.candidate_label = None

        return self.snapshot(committed=committed, speak_requested=speak_requested)

    def snapshot(self, committed: bool, speak_requested: bool) -> dict:
        sentence = self._to_sentence(self.state.tokens)
        self.state.sentence = sentence
        return {
            "tokens": list(self.state.tokens),
            "sentence": sentence,
            "committed": committed,
            "speak_requested": speak_requested,
        }

    def _to_sentence(self, tokens: list[str]) -> str:
        if not tokens:
            return ""

        return self.grammar.correct(tokens)

    def _commit_label(self, label: str) -> bool:
        now = time.monotonic()

        if label == "CLEAR":
            self.state.tokens.clear()
            self.state.last_committed_label = label
            self.state.last_commit_at = now
            return True

        if label == "DELETE":
            if self.state.tokens:
                self.state.tokens.pop()
            self.state.last_committed_label = label
            self.state.last_commit_at = now
            return True

        if label == "SPEAK":
            self.state.last_committed_label = label
            self.state.last_commit_at = now
            return bool(self.state.tokens)

        if (
            label == self.state.last_committed_label
            and now - self.state.last_commit_at < self.settings.speech_cooldown_seconds
        ):
            return False

        if label not in self.CONTROL_TOKENS:
            self.state.tokens.append(label)

        self.state.last_committed_label = label
        self.state.last_commit_at = now
        return True
