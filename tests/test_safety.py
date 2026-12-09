from src.safety import needs_emergency_notice


def test_flags_emergencies():
    for q in ["I have chest pain and my arm is numb", "thinking about suicide", "Possible overdose, what now?",
              "he is having a seizure", "I can't breathe"]:
        assert needs_emergency_notice(q), q


def test_ignores_ordinary_questions():
    for q in ["What is the capital of France?", "How is bronchiectasis diagnosed?", "What causes acne?"]:
        assert not needs_emergency_notice(q), q
