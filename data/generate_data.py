"""Generate deterministic simulated city, fleet, hospital, and triage data.

Syllabus module: Module I (Simulated environment setup) & Module IX (Synthetic training data).
All names, coordinates, hospitals, ambulances, and triage rows are 100% fictional
and generated solely for learning. Not for real emergencies.
"""

from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

SEED = 42
DATA_DIR = Path(__file__).resolve().parent

DISCLAIMER = "Simulation for learning. Not for real emergencies."

SYMPTOMS: List[str] = [
    # Danger signs (always Critical)
    "not_breathing",
    "unconscious",
    "severe_bleeding",
    # Cardiac signs
    "chest_pain",
    "shortness_of_breath",
    "sweating",
    # Stroke signs
    "face_drooping",
    "arm_weakness",
    "slurred_speech",
    # Trauma signs
    "head_injury",
    "suspected_fracture",
    "deep_cut",
    # Respiratory signs
    "severe_wheezing",
    "choking",
    # General / minor signs
    "high_fever",
    "dizziness",
    "nausea",
    "mild_pain",
    "minor_bruise",
]

DANGER_SIGNS = {"not_breathing", "unconscious", "severe_bleeding"}
AGE_GROUPS = ["child", "adult", "elderly"]
URGENCY_LEVELS = ["Low", "Medium", "High", "Critical"]


def euclidean_distance(a: Dict[str, object], b: Dict[str, object]) -> float:
    """Straight-line distance in km between two junctions."""
    return math.hypot(float(b["x"]) - float(a["x"]), float(b["y"]) - float(a["y"]))


def build_city(rng: random.Random) -> Dict[str, object]:
    """Build a fictional 30-junction, 53-road city on a 10 km x 10 km grid."""
    base_xs = [1.0, 2.7, 4.4, 6.2, 7.9, 9.5]
    base_ys = [8.6, 6.8, 4.9, 3.0, 1.1]

    names = [
        # Row 0 (North)
        "Pinecrest Gate", "Northfield Plaza", "Alder Crossing",
        "Northgate Circle", "Maple Ridge", "Summit Park",
        # Row 1 (North-Central)
        "Birchwood Corner", "Lakeside Mall", "Cedar Junction",
        "University Square", "Westside Depot", "Highland Terrace",
        # Row 2 (Central)
        "Millbrook Cross", "Old Market", "Central Hub",
        "Civic Plaza", "Riverside Point", "Eastline Station",
        # Row 3 (South-Central)
        "Harbor View", "Eastpark Junction", "Greenfield Walk",
        "Oakwood Square", "Station Road", "Sunset Corner",
        # Row 4 (South)
        "Meadow Lane", "Southyard Gate", "Canal Bridge",
        "Southbridge Plaza", "Willow Bend", "Valley End",
    ]

    districts = [
        "North", "North", "North", "North", "Northeast", "Northeast",
        "Northwest", "North", "Central", "Central", "West", "East",
        "West", "Central", "Central", "Central", "East", "East",
        "Southwest", "East", "Central", "South", "South", "Southeast",
        "Southwest", "South", "South", "South", "Southeast", "Southeast",
    ]

    junctions: List[Dict[str, object]] = []
    idx = 0
    for r, by in enumerate(base_ys):
        for c, bx in enumerate(base_xs):
            jx = round(max(0.4, min(9.8, bx + rng.uniform(-0.25, 0.25))), 2)
            jy = round(max(0.4, min(9.6, by + rng.uniform(-0.25, 0.25))), 2)
            junctions.append(
                {
                    "id": f"J{idx + 1:02d}",
                    "name": names[idx],
                    "district": districts[idx],
                    "x": jx,
                    "y": jy,
                }
            )
            idx += 1

    jmap = {str(j["id"]): j for j in junctions}

    # Build grid edges + 4 diagonal arterial connectors (5*5 + 6*4 + 4 = 53 roads)
    edge_specs: List[Tuple[str, str, float, str]] = []

    road_words = [
        "Oakwood", "Cedar", "Pine", "Maple", "Birch", "Willow",
        "Meadow", "Harbor", "Ridge", "Valley", "Brook", "Crest",
        "Elm", "Chestnut", "Sycamore", "Linden", "River", "Garden",
    ]
    road_types = ["Avenue", "Street", "Road", "Boulevard", "Way"]

    def make_road_name(road_num: int, is_arterial: bool) -> str:
        word = road_words[road_num % len(road_words)]
        rtype = "Boulevard" if is_arterial else road_types[road_num % len(road_types)]
        return f"{word} {rtype} {road_num:02d}"

    # Horizontal roads
    for r in range(5):
        for c in range(5):
            u = f"J{r * 6 + c + 1:02d}"
            v = f"J{r * 6 + c + 2:02d}"
            speed = 60.0 if r in (0, 2, 4) else 40.0
            edge_specs.append((u, v, speed, "arterial" if speed == 60.0 else "main"))

    # Vertical roads
    for r in range(4):
        for c in range(6):
            u = f"J{r * 6 + c + 1:02d}"
            v = f"J{(r + 1) * 6 + c + 1:02d}"
            speed = 60.0 if c in (1, 3, 5) else 35.0
            edge_specs.append((u, v, speed, "arterial" if speed == 60.0 else "local"))

    # Diagonal express connectors for richer alternate routes
    diagonals = [
        ("J02", "J09", 60.0, "express"),
        ("J09", "J16", 60.0, "express"),
        ("J14", "J21", 50.0, "main"),
        ("J21", "J28", 50.0, "main"),
    ]
    edge_specs.extend(diagonals)

    roads: List[Dict[str, object]] = []
    max_speed = 0.0
    for i, (u, v, speed, road_class) in enumerate(edge_specs, start=1):
        euclid = euclidean_distance(jmap[u], jmap[v])
        factor = rng.uniform(1.04, 1.28) if road_class != "express" else rng.uniform(1.02, 1.12)
        dist = round(euclid * factor, 2)
        # Ensure rounded distance never undercuts straight-line distance (A* admissibility)
        if dist < euclid:
            dist = round(math.ceil(euclid * 100) / 100, 2)
        max_speed = max(max_speed, speed)
        roads.append(
            {
                "id": f"R{i:02d}",
                "name": make_road_name(i, road_class in ("arterial", "express")),
                "from": u,
                "to": v,
                "distance_km": dist,
                "speed_kmh": speed,
                "traffic_factor": 1.0,
                "blocked": False,
                "road_class": road_class,
            }
        )

    return {
        "meta": {
            "city_name": "SimCity Metro (Fictional)",
            "disclaimer": DISCLAIMER,
            "units": {"distance": "km", "speed": "km/h", "time": "minutes"},
            "max_speed_kmh": max_speed,
            "seed": SEED,
        },
        "junctions": junctions,
        "roads": roads,
    }


def build_ambulances() -> Dict[str, object]:
    """Build 6 fictional ambulances (3 ALS, 3 BLS) positioned across the city."""
    return {
        "meta": {"disclaimer": DISCLAIMER, "total": 6},
        "ambulances": [
            {
                "id": "AMB-01",
                "name": "Alpha-1 (ALS)",
                "type": "ALS",
                "location": "J03",
                "status": "free",
                "equipment": ["defibrillator", "ventilator", "stroke_kit", "trauma_kit", "oxygen"],
            },
            {
                "id": "AMB-02",
                "name": "Alpha-2 (ALS)",
                "type": "ALS",
                "location": "J17",
                "status": "free",
                "equipment": ["defibrillator", "ventilator", "stroke_kit", "trauma_kit", "oxygen"],
            },
            {
                "id": "AMB-03",
                "name": "Alpha-3 (ALS)",
                "type": "ALS",
                "location": "J26",
                "status": "free",
                "equipment": ["defibrillator", "ventilator", "stroke_kit", "trauma_kit", "oxygen"],
            },
            {
                "id": "AMB-04",
                "name": "Bravo-1 (BLS)",
                "type": "BLS",
                "location": "J08",
                "status": "free",
                "equipment": ["basic_first_aid", "splints", "oxygen"],
            },
            {
                "id": "AMB-05",
                "name": "Bravo-2 (BLS)",
                "type": "BLS",
                "location": "J14",
                "status": "free",
                "equipment": ["basic_first_aid", "splints", "oxygen"],
            },
            {
                "id": "AMB-06",
                "name": "Bravo-3 (BLS)",
                "type": "BLS",
                "location": "J22",
                "status": "free",
                "equipment": ["basic_first_aid", "splints", "oxygen"],
            },
        ],
    }


def build_hospitals() -> Dict[str, object]:
    """Build 5 fictional hospitals with emergency beds and varied specialities."""
    return {
        "meta": {"disclaimer": DISCLAIMER, "total": 5},
        "hospitals": [
            {
                "id": "HSP-01",
                "name": "Central General Hospital",
                "location": "J15",
                "specialities": ["emergency", "cardiac", "trauma", "respiratory"],
                "total_beds": 10,
                "free_beds": 4,
                "emergency_capable": True,
            },
            {
                "id": "HSP-02",
                "name": "Northgate Neuro & Cardiac Center",
                "location": "J04",
                "specialities": ["emergency", "cardiac", "stroke"],
                "total_beds": 8,
                "free_beds": 3,
                "emergency_capable": True,
            },
            {
                "id": "HSP-03",
                "name": "Westside Trauma Institute",
                "location": "J11",
                "specialities": ["emergency", "trauma", "respiratory"],
                "total_beds": 8,
                "free_beds": 3,
                "emergency_capable": True,
            },
            {
                "id": "HSP-04",
                "name": "Eastpark Stroke & Medical Center",
                "location": "J20",
                "specialities": ["emergency", "stroke", "respiratory", "general"],
                "total_beds": 6,
                "free_beds": 2,
                "emergency_capable": True,
            },
            {
                "id": "HSP-05",
                "name": "Southbridge Community Hospital",
                "location": "J28",
                "specialities": ["emergency", "general", "respiratory", "cardiac"],
                "total_beds": 6,
                "free_beds": 2,
                "emergency_capable": True,
            },
        ],
    }


def label_urgency(age_group: str, active: set[str]) -> str:
    """Synthetic labelling guide for educational triage training data.

    Note: Does NOT represent real medical guidelines.
    """
    if active & DANGER_SIGNS:
        return "Critical"
    if "choking" in active:
        return "Critical"
    if "chest_pain" in active and "shortness_of_breath" in active:
        return "Critical"
    if {"face_drooping", "arm_weakness", "slurred_speech"}.issubset(active):
        return "Critical"
    if "head_injury" in active and age_group == "elderly":
        return "Critical"

    stroke_count = len(active & {"face_drooping", "arm_weakness", "slurred_speech"})
    if (
        "chest_pain" in active
        or stroke_count >= 1
        or "severe_wheezing" in active
        or ("head_injury" in active and "dizziness" in active)
        or ("shortness_of_breath" in active and age_group == "elderly")
        or ("deep_cut" in active and "dizziness" in active)
    ):
        return "High"

    if (
        "suspected_fracture" in active
        or "deep_cut" in active
        or "head_injury" in active
        or "shortness_of_breath" in active
        or ("high_fever" in active and age_group in ("child", "elderly"))
        or ("sweating" in active and "dizziness" in active)
    ):
        return "Medium"

    return "Low"


def sample_case(rng: random.Random, archetype: str) -> Tuple[str, set[str]]:
    """Sample a plausible synthetic symptom bundle from an archetype."""
    age_group = rng.choices(AGE_GROUPS, weights=[0.2, 0.5, 0.3], k=1)[0]
    active: set[str] = set()

    if archetype == "danger":
        active.add(rng.choice(sorted(DANGER_SIGNS)))
        extras = rng.sample(
            ["chest_pain", "shortness_of_breath", "head_injury", "sweating", "dizziness"],
            k=rng.randint(0, 2),
        )
        active.update(extras)
    elif archetype == "cardiac":
        active.add("chest_pain")
        if rng.random() < 0.6:
            active.add("shortness_of_breath")
        if rng.random() < 0.55:
            active.add("sweating")
        if rng.random() < 0.3:
            active.add("dizziness")
        if rng.random() < 0.25:
            active.add("nausea")
    elif archetype == "stroke":
        k = rng.choices([1, 2, 3], weights=[0.35, 0.35, 0.30], k=1)[0]
        active.update(rng.sample(["face_drooping", "arm_weakness", "slurred_speech"], k=k))
        if rng.random() < 0.4:
            active.add("dizziness")
    elif archetype == "trauma":
        active.add(rng.choice(["head_injury", "suspected_fracture", "deep_cut"]))
        if rng.random() < 0.35:
            active.add(rng.choice(["dizziness", "mild_pain", "minor_bruise"]))
    elif archetype == "respiratory":
        active.add(rng.choice(["severe_wheezing", "choking", "shortness_of_breath"]))
        if rng.random() < 0.4:
            active.add("dizziness")
    else:  # minor / general
        pool = ["high_fever", "dizziness", "nausea", "mild_pain", "minor_bruise"]
        active.update(rng.sample(pool, k=rng.randint(1, 2)))
        if rng.random() < 0.15:
            active.add("sweating")

    return age_group, active


def build_triage_rows(rng: random.Random, total_rows: int = 500) -> List[Dict[str, object]]:
    """Build ~500 synthetic triage rows with ~8% noise on non-danger-sign rows."""
    archetypes = ["danger", "cardiac", "stroke", "trauma", "respiratory", "minor"]
    weights = [0.16, 0.17, 0.15, 0.18, 0.14, 0.20]

    rows: List[Dict[str, object]] = []
    for _ in range(total_rows):
        archetype = rng.choices(archetypes, weights=weights, k=1)[0]
        age_group, active = sample_case(rng, archetype)
        urgency = label_urgency(age_group, active)

        # Controlled noise (~8%) ONLY when no danger sign is present
        if not (active & DANGER_SIGNS) and rng.random() < 0.08:
            level_idx = URGENCY_LEVELS.index(urgency)
            choices = []
            if level_idx > 0:
                choices.append(level_idx - 1)
            if level_idx < len(URGENCY_LEVELS) - 1:
                choices.append(level_idx + 1)
            urgency = URGENCY_LEVELS[rng.choice(choices)]

        row: Dict[str, object] = {"age_group": age_group}
        for sym in SYMPTOMS:
            row[sym] = 1 if sym in active else 0
        row["urgency"] = urgency
        rows.append(row)

    return rows


def main() -> None:
    """Write all simulated data files deterministically using SEED."""
    rng = random.Random(SEED)

    city = build_city(rng)
    ambulances = build_ambulances()
    hospitals = build_hospitals()
    triage_rows = build_triage_rows(rng, total_rows=500)

    (DATA_DIR / "city.json").write_text(json.dumps(city, indent=2), encoding="utf-8")
    (DATA_DIR / "ambulances.json").write_text(json.dumps(ambulances, indent=2), encoding="utf-8")
    (DATA_DIR / "hospitals.json").write_text(json.dumps(hospitals, indent=2), encoding="utf-8")

    csv_path = DATA_DIR / "triage.csv"
    fieldnames = ["age_group", *SYMPTOMS, "urgency"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(triage_rows)

    print(
        f"Generated: {len(city['junctions'])} junctions, {len(city['roads'])} roads, "
        f"{len(ambulances['ambulances'])} ambulances, {len(hospitals['hospitals'])} hospitals, "
        f"{len(triage_rows)} triage rows."
    )


if __name__ == "__main__":
    main()
