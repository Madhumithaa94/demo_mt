from langdetect import detect
from typing import List

def validate_input(texts: List[str]) -> None:
    if not texts:
        raise ValueError("STT input array is empty")

    if not all(isinstance(t, str) for t in texts):
        raise TypeError("STT input must be List[str]")


def detect_language(text: str) -> str:
    """
    Detect language from text.
    Returns: 'en' or 'hi'
    """
    try:
        lang = detect(text)
        if lang.startswith("hi"):
            return "hi"
        return "en"
    except Exception:
        return "en"
