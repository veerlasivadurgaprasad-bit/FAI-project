"""Phase 1 tests: verify project structure and simulated data integrity."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def load_json(name: str) -> dict:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def test_required_folders_exist() -> None:
    expected = [
        "data", "knowledge", "triage", "search",
        "assignment", "planning", "agent", "llm", "tests", "docs",
    ]
    for folder in expected:
        assert (ROOT / folder).is_dir(), f"Missing folder: {folder}"


def test_city_size_and_connectivity() -> None:
    city = load_json("city.json")
    junctions = city["junctions"]
    roads = city["roads"]

    assert 25 <= len(junctions) <= 35, f"Expected ~30 junctions, got {len(junctions)}"
    assert 45 <= len(roads) <= 60, f"Expected ~50 roads, got {len(roads)}"

    j_ids = {j["id"] for j in junctions}
    assert len(j_ids) == len(junctions), "Duplicate junction IDs"

    adj = {jid: [] for jid in j_ids}
    seen_edges = set()
    for r in roads:
        u, v = r["from"], r["to"]
        assert u in j_ids and v in j_ids, f"Invalid road endpoints: {u}, {v}"
        assert u != v, f"Self-loop on {u}"
        pair = tuple(sorted((u, v)))
        assert pair not in seen_edges, f"Duplicate road between {u} and {v}"
        seen_edges.add(pair)
        assert r["speed_kmh"] > 0
        assert r["traffic_factor"] >= 1.0
        adj[u].append(v)
        adj[v].append(u)

    # BFS connectivity check
    start = next(iter(j_ids))
    visited = {start}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        for nxt in adj[cur]:
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    assert visited == j_ids, "City graph is not fully connected"


def test_road_distance_admissible_for_astar() -> None:
    city = load_json("city.json")
    jmap = {j["id"]: j for j in city["junctions"]}
    max_speed = city["meta"]["max_speed_kmh"]

    for r in city["roads"]:
        a, b = jmap[r["from"]], jmap[r["to"]]
        straight = math.hypot(b["x"] - a["x"], b["y"] - a["y"])
        assert r["distance_km"] >= straight - 1e-9, (
            f"Road {r['id']} distance {r['distance_km']} < straight-line {straight:.4f}"
        )
        assert r["speed_kmh"] <= max_speed


def test_ambulances_data() -> None:
    city = load_json("city.json")
    j_ids = {j["id"] for j in city["junctions"]}
    data = load_json("ambulances.json")
    ambulances = data["ambulances"]

    assert len(ambulances) == 6
    ids = {a["id"] for a in ambulances}
    assert len(ids) == 6
    types = {a["type"] for a in ambulances}
    assert types == {"ALS", "BLS"}
    for a in ambulances:
        assert a["location"] in j_ids
        assert a["status"] in {"free", "busy"}


def test_hospitals_data() -> None:
    city = load_json("city.json")
    j_ids = {j["id"] for j in city["junctions"]}
    data = load_json("hospitals.json")
    hospitals = data["hospitals"]

    assert len(hospitals) == 5
    ids = {h["id"] for h in hospitals}
    assert len(ids) == 5
    covered = set()
    for h in hospitals:
        assert h["location"] in j_ids
        assert 0 <= h["free_beds"] <= h["total_beds"]
        assert h["total_beds"] > 0
        covered.update(h["specialities"])

    for needed in {"emergency", "cardiac", "stroke", "trauma", "respiratory", "general"}:
        assert needed in covered, f"No hospital covers speciality: {needed}"


def test_triage_csv_quality_and_safety() -> None:
    csv_path = DATA_DIR / "triage.csv"
    assert csv_path.is_file()

    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 500
    valid_urgencies = {"Critical", "High", "Medium", "Low"}
    counts = Counter()

    for row in rows:
        assert row["age_group"] in {"child", "adult", "elderly"}
        assert row["urgency"] in valid_urgencies
        counts[row["urgency"]] += 1
        # Safety invariant: danger signs are never downgraded by synthetic noise
        if (
            row["not_breathing"] == "1"
            or row["unconscious"] == "1"
            or row["severe_bleeding"] == "1"
        ):
            assert row["urgency"] == "Critical"

    for level in valid_urgencies:
        assert counts[level] >= 40, f"Class {level} underrepresented: {counts[level]}"
