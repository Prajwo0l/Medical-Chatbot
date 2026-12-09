"""Safety layer for a public medical chatbot. Deliberately simple and conservative: it only
adds an emergency notice in front of the answer; it never blocks or replaces a response."""
import re

EMERGENCY = re.compile(
    r"\b(chest pain|heart attack|can'?t breathe|cannot breathe|difficulty breathing|stroke|"
    r"overdose|suicid\w*|kill myself|end my life|self[- ]harm|severe bleeding|unconscious|"
    r"seizure|anaphyla\w*|poison\w*)\b",
    re.IGNORECASE,
)

EMERGENCY_NOTICE = (
    "If this is an emergency, contact your local emergency number or go to the nearest "
    "hospital now. If you are thinking about harming yourself, please reach out to a crisis "
    "line or someone you trust right away."
)

DISCLAIMER = (
    "General information from a reference book, not medical advice. "
    "See a qualified clinician for diagnosis or treatment."
)


def needs_emergency_notice(text: str) -> bool:
    return bool(EMERGENCY.search(text))
