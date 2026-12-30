"""Rule base for emergency triage, ambulance class, and hospital speciality.

Syllabus module: Module V — Logical Inference (Production Rules).
Rules are plain IF-THEN structures used identically by both forward chaining
(computing urgency) and backward chaining (explaining why).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Tuple

URGENCY_ORDER: List[str] = ["Low", "Medium", "High", "Critical"]
URGENCY_RANK = {level: idx for idx, level in enumerate(URGENCY_ORDER)}


def higher_urgency(a: str, b: str) -> str:
    """Return the more urgent of two urgency labels."""
    return a if URGENCY_RANK.get(a, 0) >= URGENCY_RANK.get(b, 0) else b


@dataclass(frozen=True)
class Rule:
    """A single IF-THEN rule: if all conditions match, infer conclusion."""

    id: str
    conditions: Tuple[Tuple[str, Any], ...]
    conclusion: Tuple[str, Any]
    description: str


RULES: List[Rule] = [
    # --- Intermediate clinical pattern rules (simulated) ---
    Rule(
        "R01",
        (("has_danger_sign", True),),
        ("urgency", "Critical"),
        "Any danger sign (not breathing, unconscious, severe bleeding) is Critical.",
    ),
    Rule(
        "R02",
        (("symptom:choking", True),),
        ("urgency", "Critical"),
        "Choking / blocked airway is Critical.",
    ),
    Rule(
        "R03",
        (("symptom:chest_pain", True), ("symptom:shortness_of_breath", True)),
        ("urgency", "Critical"),
        "Chest pain together with shortness of breath is Critical.",
    ),
    Rule(
        "R04",
        (("all_stroke_signs", True),),
        ("urgency", "Critical"),
        "All three stroke signs together (face drooping, arm weakness, slurred speech) are Critical.",
    ),
    Rule(
        "R05",
        (("symptom:head_injury", True), ("age_group", "elderly")),
        ("urgency", "Critical"),
        "Head injury in an elderly patient is Critical.",
    ),
    # --- High urgency rules ---
    Rule(
        "R06",
        (("symptom:chest_pain", True),),
        ("urgency", "High"),
        "Chest pain indicates High urgency.",
    ),
    Rule(
        "R07",
        (("any_stroke_sign", True),),
        ("urgency", "High"),
        "Any stroke sign (face drooping, arm weakness, slurred speech) indicates High urgency.",
    ),
    Rule(
        "R08",
        (("symptom:severe_wheezing", True),),
        ("urgency", "High"),
        "Severe wheezing indicates High urgency.",
    ),
    Rule(
        "R09",
        (("symptom:head_injury", True), ("symptom:dizziness", True)),
        ("urgency", "High"),
        "Head injury with dizziness indicates High urgency.",
    ),
    Rule(
        "R10",
        (("symptom:shortness_of_breath", True), ("age_group", "elderly")),
        ("urgency", "High"),
        "Shortness of breath in an elderly patient indicates High urgency.",
    ),
    Rule(
        "R11",
        (("symptom:deep_cut", True), ("symptom:dizziness", True)),
        ("urgency", "High"),
        "Deep cut with dizziness indicates High urgency.",
    ),
    # --- Medium urgency rules ---
    Rule(
        "R12",
        (("symptom:suspected_fracture", True),),
        ("urgency", "Medium"),
        "Suspected fracture indicates Medium urgency.",
    ),
    Rule(
        "R13",
        (("symptom:deep_cut", True),),
        ("urgency", "Medium"),
        "Deep cut indicates Medium urgency.",
    ),
    Rule(
        "R14",
        (("symptom:head_injury", True),),
        ("urgency", "Medium"),
        "Head injury indicates Medium urgency.",
    ),
    Rule(
        "R15",
        (("symptom:shortness_of_breath", True),),
        ("urgency", "Medium"),
        "Shortness of breath indicates Medium urgency.",
    ),
    Rule(
        "R16",
        (("symptom:high_fever", True), ("age_group", "child")),
        ("urgency", "Medium"),
        "High fever in a child indicates Medium urgency.",
    ),
    Rule(
        "R17",
        (("symptom:high_fever", True), ("age_group", "elderly")),
        ("urgency", "Medium"),
        "High fever in an elderly patient indicates Medium urgency.",
    ),
    Rule(
        "R18",
        (("symptom:sweating", True), ("symptom:dizziness", True)),
        ("urgency", "Medium"),
        "Cold sweating with dizziness indicates Medium urgency.",
    ),
    # --- Speciality mapping rules ---
    Rule(
        "S01",
        (("any_stroke_sign", True),),
        ("speciality", "stroke"),
        "Stroke signs require a stroke-capable hospital.",
    ),
    Rule(
        "S02",
        (("symptom:chest_pain", True),),
        ("speciality", "cardiac"),
        "Chest pain requires a cardiac-capable hospital.",
    ),
    Rule(
        "S03",
        (("symptom:severe_bleeding", True),),
        ("speciality", "trauma"),
        "Severe bleeding requires a trauma-capable hospital.",
    ),
    Rule(
        "S04",
        (("symptom:head_injury", True),),
        ("speciality", "trauma"),
        "Head injury requires a trauma-capable hospital.",
    ),
    Rule(
        "S05",
        (("symptom:suspected_fracture", True),),
        ("speciality", "trauma"),
        "Suspected fracture requires a trauma-capable hospital.",
    ),
    Rule(
        "S06",
        (("symptom:deep_cut", True),),
        ("speciality", "trauma"),
        "Deep cut requires a trauma-capable hospital.",
    ),
    Rule(
        "S07",
        (("symptom:not_breathing", True),),
        ("speciality", "respiratory"),
        "Not breathing requires a respiratory-capable emergency hospital.",
    ),
    Rule(
        "S08",
        (("symptom:choking", True),),
        ("speciality", "respiratory"),
        "Choking requires a respiratory-capable emergency hospital.",
    ),
    Rule(
        "S09",
        (("symptom:severe_wheezing", True),),
        ("speciality", "respiratory"),
        "Severe wheezing requires a respiratory-capable hospital.",
    ),
    Rule(
        "S10",
        (("symptom:shortness_of_breath", True),),
        ("speciality", "respiratory"),
        "Shortness of breath requires a respiratory-capable hospital.",
    ),
    # --- Ambulance type rules ---
    Rule(
        "A01",
        (("urgency", "Critical"),),
        ("ambulance_type", "ALS"),
        "Critical cases require an Advanced Life Support (ALS) ambulance.",
    ),
    Rule(
        "A02",
        (("urgency", "High"),),
        ("ambulance_type", "ALS"),
        "High urgency cases require an Advanced Life Support (ALS) ambulance.",
    ),
    Rule(
        "A03",
        (("speciality", "stroke"),),
        ("ambulance_type", "ALS"),
        "Suspected stroke cases require an ALS ambulance.",
    ),
    Rule(
        "A04",
        (("speciality", "cardiac"),),
        ("ambulance_type", "ALS"),
        "Suspected cardiac cases require an ALS ambulance.",
    ),
]
