import re


class GrammarService:
    DISPLAY_MAP = {
        "THANK_YOU": "thank you",
        "PLEASE_HELP": "please help",
        "BATHROOM": "bathroom",
        "EMERGENCY": "emergency",
        "PLEASE": "please",
        "YES": "yes",
        "NO": "no",
        "I": "I",
        "YOU": "you",
        "WE": "we",
        "THEY": "they",
        "MY": "my",
        "YOUR": "your",
        "OUR": "our",
        "WHAT": "what",
        "WHERE": "where",
        "WHEN": "when",
        "WHY": "why",
        "HOW": "how",
        "WHO": "who",
        "PERIOD": ".",
    }

    def pretty_label(self, label: str) -> str:
        return self.DISPLAY_MAP.get(label, label.replace("_", " ").title())

    def normalize_token(self, token: str) -> str:
        if token == "PERIOD":
            return "."
        return self.DISPLAY_MAP.get(token, token.replace("_", " ").lower())

    def correct(self, tokens: list[str]) -> str:
        if not tokens:
            return ""

        words = [self.normalize_token(token) for token in tokens if token not in {"SPACE"}]
        sentence = " ".join(word for word in words if word != ".").strip()
        sentence = re.sub(r"\s+", " ", sentence)
        sentence = sentence.replace(" i ", " I ")
        sentence = sentence.strip()

        if "." in words and sentence:
            sentence = sentence.rstrip(".") + "."
        elif sentence:
            sentence = sentence.rstrip(".") + "."

        if sentence:
            sentence = sentence[0].upper() + sentence[1:]

        sentence = sentence.replace("thank you please", "thank you, please")
        sentence = sentence.replace("please help", "please help")
        return sentence

