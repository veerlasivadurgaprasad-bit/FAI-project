"""Phase 4 tests: CSP constraints, edge cases, stroke/bed rules, and batch ordering."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from assignment import (
    DispatchRequest,
    load_ambulances,
    load_hospitals,
    solve_assignment,
    solve_batch_assignment,
)
from search import a_star_search, load_city_graph


def test_busy_ambulance_never_assigned() -> None:
    """Acceptance test 4: a busy ambulance is never assigned, even if closest."""
    graph = load_city_graph()
    ambs = load_ambulances()
    hosps = load_hospitals()

    # Mark AMB-02 (right at J17) as busy
    for a in ambs:
        if a.id == "AMB-02":
            a.status = "busy"

    req = DispatchRequest("REQ-1", "P1", "J17", "Critical", "ALS", "cardiac")
    res = solve_assignment(req, graph, ambs, hosps)

    assert res.status == "assigned"
    assert res.ambulance is not None and res.ambulance.id != "AMB-02"
    assert any("AMB-02" in line and "busy" in line for line in res.rejected_ambulances)


def test_stroke_case_goes_to_stroke_hospital_with_bed() -> None:
    """Acceptance test 5: stroke case picks a reachable stroke hospital with a bed."""
    graph = load_city_graph()
    ambs = load_ambulances()
    hosps = load_hospitals()

    # Central patient right next to HSP-01 (no stroke unit!) must skip HSP-01
    req = DispatchRequest("REQ-2", "P2", "J15", "Critical", "ALS", "stroke")
    res = solve_assignment(req, graph, ambs, hosps)

    assert res.status == "assigned"
    assert res.hospital is not None
    assert "stroke" in res.hospital.specialities
    assert res.hospital.free_beds > 0
    assert any("HSP-01" in line and "stroke" in line for line in res.rejected_hospitals)


def test_full_hospital_never_chosen() -> None:
    """Acceptance test 6: a full hospital (0 free beds) is never chosen."""
    graph = load_city_graph()
    ambs = load_ambulances()
    hosps = load_hospitals()

    # Empty out HSP-01 right at J15
    for h in hosps:
        if h.id == "HSP-01":
            h.free_beds = 0

    req = DispatchRequest("REQ-3", "P3", "J15", "High", "ALS", "cardiac")
    res = solve_assignment(req, graph, ambs, hosps)

    assert res.status == "assigned"
    assert res.hospital is not None and res.hospital.id != "HSP-01"
    assert any("HSP-01" in line and "full" in line for line in res.rejected_hospitals)


def test_chosen_pair_minimizes_total_travel_time() -> None:
    graph = load_city_graph()
    ambs = load_ambulances()
    hosps = load_hospitals()
    req = DispatchRequest("REQ-4", "P4", "J14", "Medium", "BLS", "trauma")
    res = solve_assignment(req, graph, ambs, hosps)
    assert res.status == "assigned"

    # Exhaustively check every valid pair has >= total cost
    best_manual = math.inf
    for a in ambs:
        for h in hosps:
            if a.status == "free" and h.free_beds > 0 and "trauma" in h.specialities:
                c1 = a_star_search(graph, a.location, req.location).cost
                c2 = a_star_search(graph, req.location, h.location).cost
                best_manual = min(best_manual, c1 + c2)
    assert math.isclose(res.total_cost, best_manual, abs_tol=1e-9)


def test_edge_case_no_free_ambulance_queues() -> None:
    """Acceptance test 7a: all busy -> queued with clear message."""
    graph = load_city_graph()
    ambs = load_ambulances()
    hosps = load_hospitals()
    for a in ambs:
        a.status = "busy"

    req = DispatchRequest("REQ-5", "P5", "J15", "Critical", "ALS", "cardiac")
    res = solve_assignment(req, graph, ambs, hosps)
    assert res.status == "queued"
    assert "busy" in res.message.lower()


def test_edge_case_no_als_available_queues() -> None:
    """If only BLS units are free for an ALS case, queue with a clear message."""
    graph = load_city_graph()
    ambs = load_ambulances()
    hosps = load_hospitals()
    for a in ambs:
        if a.type == "ALS":
            a.status = "busy"

    req = DispatchRequest("REQ-6", "P6", "J15", "Critical", "ALS", "cardiac")
    res = solve_assignment(req, graph, ambs, hosps)
    assert res.status == "queued"
    assert "als" in res.message.lower()


def test_edge_case_speciality_fallback_with_warning() -> None:
    """Acceptance test 7b: no stroke bed -> emergency hospital with warning."""
    graph = load_city_graph()
    ambs = load_ambulances()
    hosps = load_hospitals()
    for h in hosps:
        if "stroke" in h.specialities:
            h.free_beds = 0

    req = DispatchRequest("REQ-7", "P7", "J15", "Critical", "ALS", "stroke")
    res = solve_assignment(req, graph, ambs, hosps)
    assert res.status == "assigned_with_warning"
    assert res.used_speciality_fallback is True
    assert res.hospital is not None and res.hospital.free_beds > 0
    assert "warning" in res.warning.lower()


def test_edge_case_no_beds_anywhere_manual_action() -> None:
    """Acceptance test 7c: zero beds anywhere -> manual_action."""
    graph = load_city_graph()
    ambs = load_ambulances()
    hosps = load_hospitals()
    for h in hosps:
        h.free_beds = 0

    req = DispatchRequest("REQ-8", "P8", "J15", "High", "ALS", "trauma")
    res = solve_assignment(req, graph, ambs, hosps)
    assert res.status == "manual_action"
    assert "no free hospital beds" in res.message.lower()


def test_edge_case_no_open_route_manual_action() -> None:
    """Acceptance test 7d: isolated patient -> manual_action."""
    graph = load_city_graph()
    ambs = load_ambulances()
    hosps = load_hospitals()
    for _nbr, _cost, rid in graph.neighbors("J01"):
        graph.set_road_blocked(rid, True)

    req = DispatchRequest("REQ-9", "P9", "J01", "Critical", "ALS", "cardiac")
    res = solve_assignment(req, graph, ambs, hosps)
    assert res.status == "manual_action"
    assert "no open route" in res.message.lower()


def test_batch_assignment_prioritizes_urgency_and_respects_resources() -> None:
    """F8: most urgent first, one patient per ambulance, beds decremented."""
    graph = load_city_graph()
    ambs = load_ambulances()
    hosps = load_hospitals()
    # Give HSP-02 only 1 bed and HSP-04 0 beds so only 1 stroke bed exists
    for h in hosps:
        if h.id == "HSP-02":
            h.free_beds = 1
        elif h.id == "HSP-04":
            h.free_beds = 0

    requests = [
        DispatchRequest("R-LOW", "LowCase", "J14", "Low", "BLS", "general"),
        DispatchRequest("R-CRIT", "CritStroke", "J04", "Critical", "ALS", "stroke"),
        DispatchRequest("R-HIGH", "HighStroke", "J05", "High", "ALS", "stroke"),
    ]
    results = solve_batch_assignment(requests, graph, ambs, hosps)

    assert [r.request_id for r in results] == ["R-CRIT", "R-HIGH", "R-LOW"]
    assert results[0].status == "assigned"
    assert results[0].hospital is not None and results[0].hospital.id == "HSP-02"
    # Second stroke patient must trigger fallback because HSP-02's last bed was reserved
    assert results[1].status == "assigned_with_warning"
    # All 3 patients got distinct ambulances
    assigned_ambs = [r.ambulance.id for r in results if r.ambulance is not None]
    assert len(assigned_ambs) == len(set(assigned_ambs)) == 3
