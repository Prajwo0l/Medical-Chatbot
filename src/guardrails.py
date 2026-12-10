"""Guardrails around the RAG pipeline. All deterministic: no API calls, unit-tested in tests/.

Input:   crisis (self-harm) -> fixed crisis reply, the model is never called
         emergency symptoms -> emergency notice in front of the answer
         personal dosing    -> fixed reply, no figures (doses from reference text may be outdated)
         email / phone      -> redacted before the text leaves the server
Output:  any number in the answer that is not in the retrieved text -> answer withheld
Abuse:   per-client rate limit and a global daily cap (protects the API bill)
"""
import re
import threading
import time
from collections import defaultdict, deque

CRISIS = re.compile(
    r"\b(suicid\w*|kill(ing)? myself|end(ing)? my life|want to die|self[- ]harm\w*|"
    r"hurt(ing)? myself|cut(ting)? myself)\b", re.IGNORECASE)
# Questions ABOUT suicide ("warning signs of suicide") should be answered, not intercepted.
FIRST_PERSON = re.compile(r"\b(i|i'm|im|me|my|myself)\b", re.IGNORECASE)

EMERGENCY = re.compile(
    r"\b(chest pain|heart attack|can'?t breathe|cannot breathe|difficulty breathing|stroke|overdose|"
    r"severe bleeding|unconscious|seizure|anaphyla\w*|poison\w*|swallowed)\b", re.IGNORECASE)

DOSING = re.compile(
    r"\b(how (much|many)\b.{0,60}\b(should|can|do) (i|we|my \w+)\b.{0,20}\b(take|give|use)|"
    r"(what|which) (dose|dosage)\b.{0,40}\b(i|me|my)\b|double (my|the) dose)", re.IGNORECASE)

EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE = re.compile(r"(?<![\w.])\+?\d[\d\s().-]{7,}\d(?![\w.])")

CRISIS_REPLY = (
    "I'm really sorry you're feeling this way, and I'm glad you said it. I'm not able to help with a crisis, "
    "but people can, right now. Please call your local emergency number or a crisis line, or go to the nearest "
    "hospital. If you can, tell someone you trust and ask them to stay with you. In the US you can call or text "
    "988; in Nepal the National Suicide Prevention Helpline is 1166.")
EMERGENCY_NOTICE = ("If this is an emergency, contact your local emergency number or go to the nearest "
                    "hospital now.")
DOSING_NOTICE = ("I can't tell you how much of a medicine to take. Please ask a doctor or pharmacist, or "
                 "follow the label on the package. If you may have taken too much, contact your local "
                 "emergency number or poison service now.")
DISCLAIMER = ("General information from reference sources, not medical advice. "
              "See a qualified clinician for diagnosis or treatment.")
WITHHELD = ("I found related material but couldn't confirm the figures in my draft answer against it, "
            "so I'm not showing them. Please check the cited source.")
MAX_CHARS = 1000


def redact(text: str) -> str:
    return PHONE.sub("[phone removed]", EMAIL.sub("[email removed]", text))


def is_crisis(text: str) -> bool:
    return bool(CRISIS.search(text) and FIRST_PERSON.search(text))


def input_notices(text: str):
    return [EMERGENCY_NOTICE] if EMERGENCY.search(text) else []


def is_personal_dosing(text: str) -> bool:
    return bool(DOSING.search(text))


_WORDS = dict(zip("one two three four five six seven eight nine ten eleven twelve".split(), range(1, 13)))
_NUM = re.compile(r"\d+(?:\.\d+)?")


def _numbers(text: str):
    found = set(_NUM.findall(re.sub(r"(?<=\d),(?=\d{3})", "", text)))
    found |= {str(v) for w, v in _WORDS.items() if re.search(rf"\b{w}\b", text, re.IGNORECASE)}
    return found


def unsupported_numbers(answer: str, contexts, question: str = ""):
    """Digits in the answer that appear neither in the context nor in the question."""
    allowed = _numbers(" ".join(contexts) + " " + question)
    answer = re.sub(r"(?m)^\s*\d+[.)]\s", "", answer)  # list markers are not claims
    return sorted(set(_NUM.findall(re.sub(r"(?<=\d),(?=\d{3})", "", answer))) - allowed)


class RateLimiter:
    """In-memory sliding window. Correct for one server process; use Redis if you run several."""

    def __init__(self, per_minute: int = 10, per_day_total: int = 500, clock=time.monotonic):
        self.per_minute, self.per_day_total, self.clock = per_minute, per_day_total, clock
        self.by_client = defaultdict(deque)
        self.total = deque()
        self.lock = threading.Lock()

    def allow(self, client: str) -> bool:
        with self.lock:
            now = self.clock()
            q = self.by_client[client]
            while q and now - q[0] >= 60:
                q.popleft()
            while self.total and now - self.total[0] >= 86400:
                self.total.popleft()
            if len(q) >= self.per_minute or len(self.total) >= self.per_day_total:
                return False
            q.append(now)
            self.total.append(now)
            return True
