"""Optional free-text symptom parser powered by Google Gemini (google-genai).

Syllabus module: Module I — LLM API Key Handling & Error Safety.
Strict safety boundaries:
1. NEVER sends patient names or locations to the LLM (symptom text only).
2. ONLY extracts candidate symptom IDs from the fixed SYMPTOM_IDS list (plus optional
   age_group hint). The user must confirm them in the UI.
3. NEVER decides urgency, ambulance, route, or hospital.
4. Fails gracefully offline when no API key is set or when an API call fails.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

from knowledge.ontology import AGE_GROUPS, SYMPTOM_IDS

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


@dataclass
class LLMParseResult:
    """Validated result of extracting fixed-list symptoms from free text."""

    available: bool
    success: bool
    suggested_symptoms: List[str] = field(default_factory=list)
    suggested_age_group: Optional[str] = None
    error: str = ""
    source: str = "unavailable"  # "gemini", "unavailable", "error"


def get_api_key() -> str:
    """Load GEMINI_API_KEY from .env, environment, or Streamlit Cloud secrets."""
    if ENV_PATH.is_file():
        load_dotenv(dotenv_path=ENV_PATH, override=False)
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        try:
            import streamlit as st

            if hasattr(st, "secrets") and "GEMINI_API_KEY" in st.secrets:
                key = str(st.secrets["GEMINI_API_KEY"]).strip()
        except Exception:  # noqa: BLE001 — safe outside Streamlit runtime
            key = ""
    if key == "your_api_key_here":
        return ""
    return key


def get_model_name() -> str:
    """Load optional GEMINI_MODEL from environment or Streamlit Cloud secrets."""
    model = os.getenv("GEMINI_MODEL", "").strip()
    if not model:
        try:
            import streamlit as st

            if hasattr(st, "secrets") and "GEMINI_MODEL" in st.secrets:
                model = str(st.secrets["GEMINI_MODEL"]).strip()
        except Exception:  # noqa: BLE001
            model = ""
    return model or "gemini-2.5-flash"


def is_llm_configured() -> bool:
    """Return True if a non-placeholder API key is configured."""
    return bool(get_api_key())


def _extract_json_object(raw_text: str) -> dict:
    """Parse JSON even if wrapped in a markdown code fence."""
    cleaned = raw_text.strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        raise ValueError("LLM response did not contain a JSON object.")
    return json.loads(match.group(0))


def sanitize_llm_output(payload: dict) -> tuple[List[str], Optional[str]]:
    """Keep ONLY valid IDs from SYMPTOM_IDS and AGE_GROUPS."""
    raw_syms = payload.get("symptoms", [])
    valid_syms: List[str] = []
    if isinstance(raw_syms, list):
        for s in raw_syms:
            if isinstance(s, str) and s in SYMPTOM_IDS and s not in valid_syms:
                valid_syms.append(s)

    raw_age = payload.get("age_group")
    valid_age = raw_age if isinstance(raw_age, str) and raw_age in AGE_GROUPS else None
    return valid_syms, valid_age


def parse_free_text_symptoms(free_text: str) -> LLMParseResult:
    """Turn free-text symptom notes into candidate checklist items via Gemini.

    Privacy: pass ONLY the symptom description string (never the patient name).
    If no API key is configured or any error happens, return safely so the
    offline checklist continues to work smoothly.
    """
    text = free_text.strip()
    if not text:
        return LLMParseResult(
            available=is_llm_configured(),
            success=False,
            error="Please type a short symptom description first.",
            source="error",
        )

    api_key = get_api_key()
    if not api_key:
        return LLMParseResult(
            available=False,
            success=False,
            error=(
                "No GEMINI_API_KEY configured. The app runs fully offline — "
                "please select symptoms using the checklist below."
            ),
            source="unavailable",
        )

    model_name = get_model_name()
    prompt = (
        "You are a symptom-extraction helper for a college simulation project.\n"
        "Map the user's description ONLY to matching IDs from this exact list:\n"
        f"{json.dumps(SYMPTOM_IDS)}\n"
        f"And optionally pick age_group from {json.dumps(AGE_GROUPS)} or null.\n"
        "Do NOT give medical advice or decide urgency, ambulance, route, or hospital.\n"
        'Return strictly JSON: {"symptoms": [...], "age_group": null}.\n'
        f"User description: {text}"
    )

    try:
        from google import genai  # Lazy import so offline startup stays fast

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
        )
        raw_text = getattr(response, "text", "") or ""
        payload = _extract_json_object(raw_text)
        valid_syms, valid_age = sanitize_llm_output(payload)
        return LLMParseResult(
            available=True,
            success=True,
            suggested_symptoms=valid_syms,
            suggested_age_group=valid_age,
            source="gemini",
        )
    except Exception as exc:  # noqa: BLE001 — graceful offline fallback by design
        return LLMParseResult(
            available=True,
            success=False,
            error=f"LLM call failed ({type(exc).__name__}). Please use the symptom checklist.",
            source="error",
        )
