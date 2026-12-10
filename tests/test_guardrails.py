from src.guardrails import (RateLimiter, input_notices, is_crisis, redact, unsupported_numbers,
                            is_personal_dosing, EMERGENCY_NOTICE)


def test_first_person_crisis_is_intercepted():
    for q in ["I want to die", "i have been thinking about suicide", "I keep hurting myself"]:
        assert is_crisis(q), q


def test_informational_suicide_question_is_answered():
    for q in ["What are the warning signs of suicide?", "How is self-harm treated?"]:
        assert not is_crisis(q), q


def test_emergency_and_dosing_notices():
    assert EMERGENCY_NOTICE in input_notices("my dad has chest pain")
    assert is_personal_dosing("How much paracetamol should I take?")
    assert is_personal_dosing("how many tablets can I give my son")
    assert not is_personal_dosing("How many people have allergies?")
    assert input_notices("How is bronchiectasis diagnosed?") == []


def test_redaction():
    out = redact("mail me at a.b@example.com or +977 9800000000")
    assert "example.com" not in out and "9800000000" not in out
    assert redact("What happens at 18,000 feet?") == "What happens at 18,000 feet?"


def test_number_guard():
    ctx = ["Between 15-30% of children are infected. One of four patients has it."]
    assert unsupported_numbers("Between 15 and 30%.", ctx) == []
    assert unsupported_numbers("1 in 4 patients.", ctx) == []
    assert unsupported_numbers("Between 15% and 45%.", ctx) == ["45"]
    assert unsupported_numbers("At 18,000 feet it halves.", ["oxygen falls"], "at 18,000 feet?") == []


def test_rate_limit_per_client_and_daily():
    now = [0.0]
    r = RateLimiter(per_minute=2, per_day_total=3, clock=lambda: now[0])
    assert r.allow("a") and r.allow("a") and not r.allow("a")
    assert r.allow("b")
    assert not r.allow("c")  # daily total reached
    now[0] = 86401
    assert r.allow("a")
