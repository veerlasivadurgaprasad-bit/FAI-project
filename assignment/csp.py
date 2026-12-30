"""Backtracking CSP solver with constraint propagation for dispatch assignment.

Syllabus module: Module IV — Constraint Satisfaction Problems (CSPs).
Techniques used (plain Python):
1. Node consistency (unary constraint filtering) to prune invalid ambulances and
   hospitals while recording the exact constraint that rejected each option.
2. Backtracking search with forward checking to enforce:
   - Ambulance is free and suitable (ALS handles all; BLS handles Low/Medium).
   - One patient per ambulance (binary all-different constraint across a batch).
   - Hospital has required speciality (or emergency fallback) and a free bed.
   - Bed count propagation so two patients never claim the last bed.
   - Open A* route exists for both ambulance -> patient and patient -> hospital.
3. Objective selection: choose the valid assignment with minimum total travel time.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from assignment.models import (
    Ambulance,
    CSPAssignmentResult,
    DispatchRequest,
    Hospital,
)
from knowledge.ontology import is_a
from knowledge.rules import URGENCY_RANK
from search.graph import CityGraph
from search.informed import a_star_search
from search.models import SearchResult


def _ambulance_is_suitable(amb: Ambulance, required_type: str) -> bool:
    """Use the ontology hierarchy: ALS is_a BLS, so ALS satisfies both."""
    return is_a(amb.type, required_type)


def _filter_ambulances(
    request: DispatchRequest,
    graph: CityGraph,
    ambulances: List[Ambulance],
    used_ambulance_ids: set[str],
) -> Tuple[List[Tuple[Ambulance, SearchResult]], List[str]]:
    """Node consistency on the ambulance domain."""
    valid: List[Tuple[Ambulance, SearchResult]] = []
    rejected: List[str] = []

    for amb in ambulances:
        if amb.id in used_ambulance_ids:
            rejected.append(f"{amb.id} ({amb.name}): already assigned to another patient.")
            continue
        if amb.status != "free":
            rejected.append(f"{amb.id} ({amb.name}): busy.")
            continue
        if not _ambulance_is_suitable(amb, request.required_ambulance):
            rejected.append(
                f"{amb.id} ({amb.name}): type {amb.type} cannot handle "
                f"{request.required_ambulance}-level case."
            )
            continue

        route = a_star_search(graph, amb.location, request.location)
        if not route.found:
            rejected.append(
                f"{amb.id} ({amb.name}): no open route from {amb.location} to {request.location}."
            )
            continue
        valid.append((amb, route))

    valid.sort(key=lambda item: (item[1].cost, item[0].id))
    return valid, rejected


def _filter_hospitals(
    request: DispatchRequest,
    graph: CityGraph,
    hospitals: List[Hospital],
    remaining_beds: Dict[str, int],
    require_speciality: bool,
) -> Tuple[List[Tuple[Hospital, SearchResult]], List[str]]:
    """Node consistency on the hospital domain."""
    valid: List[Tuple[Hospital, SearchResult]] = []
    rejected: List[str] = []

    for hosp in hospitals:
        beds = remaining_beds.get(hosp.id, hosp.free_beds)
        if beds <= 0:
            rejected.append(f"{hosp.id} ({hosp.name}): full (0 free beds).")
            continue
        if require_speciality:
            if request.required_speciality not in hosp.specialities:
                rejected.append(
                    f"{hosp.id} ({hosp.name}): lacks speciality '{request.required_speciality}'."
                )
                continue
        else:
            if not hosp.emergency_capable:
                rejected.append(f"{hosp.id} ({hosp.name}): not emergency-capable.")
                continue

        route = a_star_search(graph, request.location, hosp.location)
        if not route.found:
            rejected.append(
                f"{hosp.id} ({hosp.name}): no open route from {request.location} to {hosp.location}."
            )
            continue
        valid.append((hosp, route))

    valid.sort(key=lambda item: (item[1].cost, item[0].id))
    return valid, rejected


def _backtrack_pair(
    amb_domain: List[Tuple[Ambulance, SearchResult]],
    hosp_domain: List[Tuple[Hospital, SearchResult]],
) -> Tuple[Optional[Tuple[Ambulance, SearchResult, Hospital, SearchResult]], int]:
    """Backtracking over (ambulance, hospital) picking lowest combined travel time."""
    best: Optional[Tuple[Ambulance, SearchResult, Hospital, SearchResult]] = None
    best_cost = math.inf
    explored = 0

    for amb, amb_route in amb_domain:
        # Forward check: prune branches where even the ambulance leg exceeds best_cost
        if amb_route.cost >= best_cost:
            continue
        for hosp, hosp_route in hosp_domain:
            explored += 1
            total = amb_route.cost + hosp_route.cost
            if total < best_cost:
                best_cost = total
                best = (amb, amb_route, hosp, hosp_route)

    return best, explored


def solve_assignment(
    request: DispatchRequest,
    graph: CityGraph,
    ambulances: List[Ambulance],
    hospitals: List[Hospital],
    used_ambulance_ids: Optional[set[str]] = None,
    remaining_beds: Optional[Dict[str, int]] = None,
) -> CSPAssignmentResult:
    """Assign the best valid (ambulance, hospital) pair for one patient request.

    Handles every edge case cleanly without crashing:
    - No free/suitable ambulance -> status='queued'
    - No hospital with speciality & free bed -> fallback to fastest emergency hospital + warning
    - No beds anywhere or no open route -> status='manual_action'
    """
    used_ids = used_ambulance_ids if used_ambulance_ids is not None else set()
    beds_map = (
        remaining_beds
        if remaining_beds is not None
        else {h.id: h.free_beds for h in hospitals}
    )

    # Check whether ANY free suitable ambulance exists (before checking routes)
    free_suitable = [
        a
        for a in ambulances
        if a.id not in used_ids
        and a.status == "free"
        and _ambulance_is_suitable(a, request.required_ambulance)
    ]

    amb_domain, rejected_ambs = _filter_ambulances(request, graph, ambulances, used_ids)

    # Case 1: No free suitable ambulance at all
    if not free_suitable:
        any_free = [a for a in ambulances if a.id not in used_ids and a.status == "free"]
        if not any_free:
            msg = "All ambulances are busy. Patient placed in the priority queue."
        else:
            msg = (
                f"No free {request.required_ambulance} ambulance available. "
                "Patient placed in the priority queue."
            )
        return CSPAssignmentResult(
            request_id=request.request_id,
            status="queued",
            message=msg,
            rejected_ambulances=rejected_ambs,
            reasons=[msg],
        )

    # Case 2: Free suitable ambulances exist, but none can reach the patient
    if not amb_domain:
        msg = (
            f"No open route from any free {request.required_ambulance} ambulance "
            f"to patient at {request.location}. Manual action required."
        )
        return CSPAssignmentResult(
            request_id=request.request_id,
            status="manual_action",
            message=msg,
            rejected_ambulances=rejected_ambs,
            reasons=[msg],
        )

    # Filter hospitals strictly (required speciality + free bed + open route)
    hosp_domain, rejected_hosps = _filter_hospitals(
        request, graph, hospitals, beds_map, require_speciality=True
    )
    used_fallback = False
    warning = ""

    # Fallback: no reachable hospital has both the speciality and a free bed
    if not hosp_domain:
        fallback_domain, fallback_rejected = _filter_hospitals(
            request, graph, hospitals, beds_map, require_speciality=False
        )
        if fallback_domain:
            hosp_domain = fallback_domain
            used_fallback = True
            warning = (
                f"Warning: no reachable hospital has speciality "
                f"'{request.required_speciality}' with a free bed. "
                "Assigned fastest emergency hospital with a free bed instead."
            )
            rejected_hosps = rejected_hosps + [
                f"[Fallback check] {line}" for line in fallback_rejected
            ]
        else:
            any_beds = any(beds_map.get(h.id, h.free_beds) > 0 for h in hospitals)
            if not any_beds:
                msg = (
                    "No free hospital beds are available anywhere in the city. "
                    "Manual action required."
                )
            else:
                msg = (
                    f"No open route from patient at {request.location} to any hospital "
                    "with a free bed. Manual action required."
                )
            return CSPAssignmentResult(
                request_id=request.request_id,
                status="manual_action",
                message=msg,
                rejected_ambulances=rejected_ambs,
                rejected_hospitals=rejected_hosps,
                reasons=[msg],
            )

    best, explored = _backtrack_pair(amb_domain, hosp_domain)
    assert best is not None
    amb, amb_route, hosp, hosp_route = best
    total_cost = amb_route.cost + hosp_route.cost

    reasons: List[str] = [
        f"Selected {amb.id} ({amb.name}) at {amb.location} — free, suitable ({amb.type}), "
        f"{amb_route.cost:.2f} min to patient.",
        f"Selected {hosp.id} ({hosp.name}) at {hosp.location} — "
        f"{beds_map.get(hosp.id, hosp.free_beds)} free bed(s), {hosp_route.cost:.2f} min from patient.",
        f"Lowest combined travel time: {total_cost:.2f} min ({explored} pair(s) evaluated).",
    ]
    if used_fallback:
        reasons.append(warning)
    else:
        reasons.append(
            f"Hospital matches required speciality '{request.required_speciality}'."
        )

    status = "assigned_with_warning" if used_fallback else "assigned"
    msg = (
        warning
        if used_fallback
        else f"Assigned {amb.id} and {hosp.id} (total ETA {total_cost:.2f} min)."
    )

    return CSPAssignmentResult(
        request_id=request.request_id,
        status=status,
        ambulance=amb,
        hospital=hosp,
        amb_to_patient_path=amb_route.path,
        patient_to_hosp_path=hosp_route.path,
        amb_to_patient_cost=amb_route.cost,
        patient_to_hosp_cost=hosp_route.cost,
        total_cost=total_cost,
        used_speciality_fallback=used_fallback,
        warning=warning,
        message=msg,
        rejected_ambulances=rejected_ambs,
        rejected_hospitals=rejected_hosps,
        candidates_explored=explored,
        reasons=reasons,
    )


def solve_batch_assignment(
    requests: List[DispatchRequest],
    graph: CityGraph,
    ambulances: List[Ambulance],
    hospitals: List[Hospital],
) -> List[CSPAssignmentResult]:
    """Assign multiple waiting patients most-urgent-first with forward checking.

    Enforces:
    - Higher-urgency patients are assigned before lower-urgency ones.
    - One patient per ambulance across the batch.
    - Decrements remaining hospital beds after each assignment.
    """
    ordered = sorted(
        requests,
        key=lambda r: (-URGENCY_RANK.get(r.urgency, 0), r.request_id),
    )
    used_ambs: set[str] = set()
    remaining_beds: Dict[str, int] = {h.id: h.free_beds for h in hospitals}
    results: List[CSPAssignmentResult] = []

    for req in ordered:
        res = solve_assignment(
            req,
            graph,
            ambulances,
            hospitals,
            used_ambulance_ids=used_ambs,
            remaining_beds=remaining_beds,
        )
        # Forward checking propagation: remove assigned ambulance & reserve 1 bed
        if res.ambulance is not None and res.hospital is not None:
            used_ambs.add(res.ambulance.id)
            remaining_beds[res.hospital.id] = max(0, remaining_beds[res.hospital.id] - 1)
        results.append(res)

    return results
