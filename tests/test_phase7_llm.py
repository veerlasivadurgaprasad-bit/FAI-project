"""Phase 7 tests: optional LLM intake fails safely offline and validates output."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import DispatcherAgent, PatientCase
from llm import parse_free_text_symptoms, sanitize_llm_output


def test_no_api_key_fails_gracefully_and_checklist_works(monkeypatch) -> None:
    """Acceptance test 8: with no API key, LLM returns cleanly and checklist works."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("llm.symptom_parser.ENV_PATH", Path("__nonexistent__.env"))

    res = parse_free_text_symptoms("man has chest pain and sweating")
    assert res.available is False
    assert res.success is False
    assert "checklist" in res.error.lower()

    # Checklist dispatch works completely offline
    agent = DispatcherAgent()
    outcome = agent.dispatch(
        PatientCase("OFF-1", "Offline Case", "J15", "adult", ["chest_pain", "sweating"])
    )
    assert outcome.assignment.status == "assigned"
    assert outcome.triage.required_speciality == "cardiac"


def test_sanitize_llm_output_drops_invalid_symptoms_and_age() -> None:
    raw = {
        "symptoms": ["chest_pain", "invented_symptom", "face_drooping", "chest_pain"],
        "age_group": "centenarian",
        "urgency": "Low",  # Should be completely ignored by parser
    }
    syms, age = sanitize_llm_output(raw)
    assert syms == ["chest_pain", "face_drooping"]
    assert age is None


def test_empty_free_text_rejected_cleanly() -> None:
    res = parse_free_text_symptoms("   ")
    assert res.success is False
    assert res.error
