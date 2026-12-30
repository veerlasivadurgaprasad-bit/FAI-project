"""Data models and loaders for CSP ambulance and hospital assignment.

Syllabus module: Module IV — Constraint Satisfaction Problems (CSPs).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass
class Ambulance:
    """Simulated ambulance unit."""

    id: str
    name: str
    type: str  # "ALS" or "BLS"
    location: str
    status: str = "free"  # "free" or "busy"
    equipment: List[str] = field(default_factory=list)


@dataclass
class Hospital:
    """Simulated hospital with emergency capacity and specialities."""

    id: str
    name: str
    location: str
    specialities: List[str]
    total_beds: int
    free_beds: int
    emergency_capable: bool = True


@dataclass
class DispatchRequest:
    """A patient request passed into the CSP assignment solver."""

    request_id: str
    patient_label: str
    location: str
    urgency: str
    required_ambulance: str  # "ALS" or "BLS"
    required_speciality: str


@dataclass
class CSPAssignmentResult:
    """Result and explanation from assigning an ambulance and hospital via CSP."""

    request_id: str
    status: str  # "assigned", "assigned_with_warning", "queued", "manual_action"
    ambulance: Optional[Ambulance] = None
    hospital: Optional[Hospital] = None
    amb_to_patient_path: List[str] = field(default_factory=list)
    patient_to_hosp_path: List[str] = field(default_factory=list)
    amb_to_patient_cost: float = math.inf
    patient_to_hosp_cost: float = math.inf
    total_cost: float = math.inf
    used_speciality_fallback: bool = False
    warning: str = ""
    message: str = ""
    rejected_ambulances: List[str] = field(default_factory=list)
    rejected_hospitals: List[str] = field(default_factory=list)
    candidates_explored: int = 0
    reasons: List[str] = field(default_factory=list)


def load_ambulances(path: Optional[Path] = None) -> List[Ambulance]:
    """Load the simulated ambulance fleet from JSON."""
    file_path = path or (DATA_DIR / "ambulances.json")
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    return [Ambulance(**item) for item in raw["ambulances"]]


def load_hospitals(path: Optional[Path] = None) -> List[Hospital]:
    """Load the simulated hospitals from JSON."""
    file_path = path or (DATA_DIR / "hospitals.json")
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    return [Hospital(**item) for item in raw["hospitals"]]
