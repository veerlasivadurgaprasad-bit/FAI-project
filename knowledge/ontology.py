"""Frames and a small domain ontology for ambulance triage.

Syllabus module: Module VI — Knowledge Representation (Frames & Inheritance Ontology).
Models symptoms, specialities, ambulance types, and hospital capabilities using
simple Python frame objects with single-parent `is_a` inheritance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set


@dataclass
class Frame:
    """A simple knowledge frame with a parent (`is_a`) link and named slots."""

    name: str
    parent: Optional[str] = None
    slots: Dict[str, Any] = field(default_factory=dict)


# Central ontology registry
ONTOLOGY: Dict[str, Frame] = {
    # Root & top-level concepts
    "Entity": Frame("Entity", None, {"description": "Any domain concept in AI Ambulance."}),
    "Symptom": Frame("Symptom", "Entity", {"is_danger_sign": False, "speciality": "general"}),
    "Speciality": Frame("Speciality", "Entity", {"emergency_capable": True}),
    "AmbulanceType": Frame("AmbulanceType", "Entity", {}),
    "Hospital": Frame("Hospital", "Entity", {"has_emergency_room": True}),
    # Symptom categories
    "DangerSymptom": Frame(
        "DangerSymptom",
        "Symptom",
        {"is_danger_sign": True, "default_urgency": "Critical", "speciality": "emergency"},
    ),
    "CardiacSymptom": Frame("CardiacSymptom", "Symptom", {"speciality": "cardiac"}),
    "StrokeSymptom": Frame("StrokeSymptom", "Symptom", {"speciality": "stroke"}),
    "TraumaSymptom": Frame("TraumaSymptom", "Symptom", {"speciality": "trauma"}),
    "RespiratorySymptom": Frame(
        "RespiratorySymptom", "Symptom", {"speciality": "respiratory"}
    ),
    "GeneralSymptom": Frame("GeneralSymptom", "Symptom", {"speciality": "general"}),
    # Individual symptom frames (all 19 fixed checklist symptoms)
    "not_breathing": Frame(
        "not_breathing",
        "DangerSymptom",
        {"display_name": "Not breathing", "speciality": "respiratory"},
    ),
    "unconscious": Frame(
        "unconscious",
        "DangerSymptom",
        {"display_name": "Unconscious / unresponsive", "speciality": "emergency"},
    ),
    "severe_bleeding": Frame(
        "severe_bleeding",
        "DangerSymptom",
        {"display_name": "Severe bleeding", "speciality": "trauma"},
    ),
    "chest_pain": Frame("chest_pain", "CardiacSymptom", {"display_name": "Chest pain"}),
    "shortness_of_breath": Frame(
        "shortness_of_breath",
        "RespiratorySymptom",
        {"display_name": "Shortness of breath"},
    ),
    "sweating": Frame("sweating", "CardiacSymptom", {"display_name": "Cold sweating"}),
    "face_drooping": Frame(
        "face_drooping", "StrokeSymptom", {"display_name": "Face drooping"}
    ),
    "arm_weakness": Frame(
        "arm_weakness", "StrokeSymptom", {"display_name": "Arm weakness"}
    ),
    "slurred_speech": Frame(
        "slurred_speech", "StrokeSymptom", {"display_name": "Slurred speech"}
    ),
    "head_injury": Frame("head_injury", "TraumaSymptom", {"display_name": "Head injury"}),
    "suspected_fracture": Frame(
        "suspected_fracture", "TraumaSymptom", {"display_name": "Suspected fracture"}
    ),
    "deep_cut": Frame("deep_cut", "TraumaSymptom", {"display_name": "Deep cut"}),
    "severe_wheezing": Frame(
        "severe_wheezing", "RespiratorySymptom", {"display_name": "Severe wheezing"}
    ),
    "choking": Frame(
        "choking",
        "RespiratorySymptom",
        {"display_name": "Choking / blocked airway", "is_danger_sign": False},
    ),
    "high_fever": Frame("high_fever", "GeneralSymptom", {"display_name": "High fever"}),
    "dizziness": Frame("dizziness", "GeneralSymptom", {"display_name": "Dizziness"}),
    "nausea": Frame("nausea", "GeneralSymptom", {"display_name": "Nausea / vomiting"}),
    "mild_pain": Frame("mild_pain", "GeneralSymptom", {"display_name": "Mild pain"}),
    "minor_bruise": Frame(
        "minor_bruise", "GeneralSymptom", {"display_name": "Minor bruise / scrape"}
    ),
    # Speciality frames
    "emergency": Frame(
        "emergency", "Speciality", {"display_name": "Emergency Room (General ER)"}
    ),
    "cardiac": Frame("cardiac", "emergency", {"display_name": "Cardiac Care"}),
    "stroke": Frame("stroke", "emergency", {"display_name": "Stroke Unit"}),
    "trauma": Frame("trauma", "emergency", {"display_name": "Trauma Center"}),
    "respiratory": Frame("respiratory", "emergency", {"display_name": "Respiratory Care"}),
    "general": Frame("general", "emergency", {"display_name": "General Emergency"}),
    # Ambulance type frames (ALS extends BLS capabilities)
    "BLS": Frame(
        "BLS",
        "AmbulanceType",
        {
            "display_name": "Basic Life Support",
            "equipment": ["basic_first_aid", "splints", "oxygen"],
            "can_handle": ["Low", "Medium"],
        },
    ),
    "ALS": Frame(
        "ALS",
        "BLS",
        {
            "display_name": "Advanced Life Support",
            "equipment": [
                "basic_first_aid",
                "splints",
                "oxygen",
                "defibrillator",
                "ventilator",
                "stroke_kit",
                "trauma_kit",
            ],
            "can_handle": ["Low", "Medium", "High", "Critical"],
        },
    ),
}

SYMPTOM_IDS: List[str] = [
    "not_breathing",
    "unconscious",
    "severe_bleeding",
    "chest_pain",
    "shortness_of_breath",
    "sweating",
    "face_drooping",
    "arm_weakness",
    "slurred_speech",
    "head_injury",
    "suspected_fracture",
    "deep_cut",
    "severe_wheezing",
    "choking",
    "high_fever",
    "dizziness",
    "nausea",
    "mild_pain",
    "minor_bruise",
]

AGE_GROUPS: List[str] = ["child", "adult", "elderly"]


def get_frame(name: str) -> Frame:
    """Return a frame from the ontology by name."""
    if name not in ONTOLOGY:
        raise KeyError(f"Unknown ontology frame: {name}")
    return ONTOLOGY[name]


def is_a(concept: str, ancestor: str) -> bool:
    """Check whether `concept` inherits from `ancestor` in the ontology."""
    if concept not in ONTOLOGY or ancestor not in ONTOLOGY:
        return False
    current: Optional[str] = concept
    seen: Set[str] = set()
    while current is not None and current not in seen:
        if current == ancestor:
            return True
        seen.add(current)
        current = ONTOLOGY[current].parent
    return False


def get_slot(concept: str, slot_name: str, default: Any = None) -> Any:
    """Look up a slot value on a frame, walking up parent frames if inherited."""
    current: Optional[str] = concept
    seen: Set[str] = set()
    while current is not None and current not in seen:
        frame = ONTOLOGY.get(current)
        if frame is None:
            break
        if slot_name in frame.slots:
            return frame.slots[slot_name]
        seen.add(current)
        current = frame.parent
    return default


def get_danger_signs() -> Set[str]:
    """Return all symptom IDs that inherit from DangerSymptom."""
    return {sid for sid in SYMPTOM_IDS if is_a(sid, "DangerSymptom")}


def get_symptom_display_name(symptom_id: str) -> str:
    """Return a human-readable label for a symptom ID."""
    return str(get_slot(symptom_id, "display_name", symptom_id.replace("_", " ").title()))


def get_symptom_category(symptom_id: str) -> str:
    """Return the parent category name of a symptom."""
    return str(get_frame(symptom_id).parent or "Symptom")


def ambulance_can_handle(ambulance_type: str, urgency: str) -> bool:
    """Check via ontology frames whether an ambulance type handles an urgency."""
    allowed = get_slot(ambulance_type, "can_handle", [])
    return urgency in allowed
