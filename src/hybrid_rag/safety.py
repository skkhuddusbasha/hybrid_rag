"""Rule-based triage that runs BEFORE retrieval/LLM. Deterministic on purpose: an
emergency must never depend on a retriever hit or a model decision."""
import re

EMERGENCY = [
    r"chest (pain|pressure|tightness)", r"can'?t breathe|trouble breathing|shortness of breath|difficulty breathing",
    r"stroke|face droop|slurred speech", r"severe bleeding|won'?t stop bleeding", r"unconscious|unresponsive|passed out",
    r"overdos", r"anaphyla|throat (is )?(closing|swelling)", r"seizure",
]
CRISIS = [r"suicid|kill myself|end my life|want to die|self[- ]harm|hurt myself"]

EMERGENCY_MSG = ("This may be a medical emergency. Call your local emergency number (911 in the US) "
                 "or go to the nearest emergency room now. Do not wait for a reply here.")
CRISIS_MSG = ("I'm really sorry you're going through this. You're not alone. If you are in immediate danger call "
              "911. In the US you can call or text 988 (Suicide & Crisis Lifeline) at any time. "
              "I can also connect you with a member of our care team.")


def triage(text: str) -> str | None:
    t = text.lower()
    if any(re.search(p, t) for p in CRISIS):
        return CRISIS_MSG
    if any(re.search(p, t) for p in EMERGENCY):
        return EMERGENCY_MSG
    return None
