"""Hierarchical Task Network (HTN) style planner written in plain Python.

Syllabus module: Module VII — Planning (Hierarchical Planning & Re-planning).
Decomposes emergency dispatch into 4 high-level tasks and concrete subtasks:
    1. Go to patient
    2. Stabilise patient
    3. Transport to hospital
    4. Hand over to hospital team
Supports re-planning whenever a road block or traffic change affects the active route.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from assignment.models import Ambulance, CSPAssignmentResult, Hospital
from search.graph import CityGraph
from search.informed import a_star_search


@dataclass
class PlanStep:
    """One concrete step inside a hierarchical dispatch plan."""

    phase: str  # "go_to_patient", "stabilise", "transport", "handover"
    action: str
    status: str  # "planned", "replanned", "blocked"
    details: str
    route: List[str] = field(default_factory=list)
    duration_min: float = 0.0


@dataclass
class HierarchicalPlan:
    """Complete decomposed plan with duration and re-plan metadata."""

    goal: str
    steps: List[PlanStep]
    total_duration_min: float
    valid: bool = True
    replanned: bool = False
    replan_reason: str = ""
    ambulance_id: Optional[str] = None
    hospital_id: Optional[str] = None
    amb_to_patient_path: List[str] = field(default_factory=list)
    patient_to_hosp_path: List[str] = field(default_factory=list)


def _stabilise_subtasks(urgency: str, speciality: str, amb_type: str) -> List[PlanStep]:
    """Choose concrete on-scene stabilisation steps (simulated durations)."""
    if urgency == "Critical":
        dur = 4.0
        steps = [
            PlanStep(
                "stabilise",
                "Primary airway & vitals check",
                "planned",
                f"Rapid {amb_type} assessment on scene (simulated).",
                duration_min=1.5,
            ),
            PlanStep(
                "stabilise",
                f"Critical {speciality} stabilisation",
                "planned",
                f"Prepare life-support interventions for {speciality} case (simulated).",
                duration_min=dur - 1.5,
            ),
        ]
        return steps
    if urgency == "High":
        return [
            PlanStep(
                "stabilise",
                "Vitals assessment & monitoring",
                "planned",
                f"Monitor breathing and circulation ({amb_type}, simulated).",
                duration_min=1.5,
            ),
            PlanStep(
                "stabilise",
                f"Targeted {speciality} prep",
                "planned",
                f"Stabilise patient before loading for {speciality} transport (simulated).",
                duration_min=1.5,
            ),
        ]
    return [
        PlanStep(
            "stabilise",
            "Basic first aid & check",
            "planned",
            f"Comfort patient and perform {amb_type} basic checks (simulated).",
            duration_min=2.0,
        )
    ]


def build_plan(
    patient_label: str,
    urgency: str,
    speciality: str,
    assignment: CSPAssignmentResult,
    replanned: bool = False,
    replan_reason: str = "",
) -> Optional[HierarchicalPlan]:
    """Build a 4-phase hierarchical dispatch plan from a valid CSP assignment."""
    if assignment.ambulance is None or assignment.hospital is None:
        return None

    amb: Ambulance = assignment.ambulance
    hosp: Hospital = assignment.hospital
    move_status = "replanned" if replanned else "planned"

    steps: List[PlanStep] = [
        PlanStep(
            "go_to_patient",
            f"Dispatch {amb.id} to patient",
            move_status,
            f"Route {' -> '.join(assignment.amb_to_patient_path)} "
            f"({assignment.amb_to_patient_cost:.2f} min).",
            route=list(assignment.amb_to_patient_path),
            duration_min=assignment.amb_to_patient_cost,
        )
    ]
    steps.extend(_stabilise_subtasks(urgency, speciality, amb.type))
    steps.append(
        PlanStep(
            "transport",
            f"Transport patient to {hosp.id}",
            move_status,
            f"Route {' -> '.join(assignment.patient_to_hosp_path)} "
            f"({assignment.patient_to_hosp_cost:.2f} min).",
            route=list(assignment.patient_to_hosp_path),
            duration_min=assignment.patient_to_hosp_cost,
        )
    )
    steps.append(
        PlanStep(
            "handover",
            f"Hand over at {hosp.name}",
            "planned",
            f"Pre-alert {speciality} unit and transfer patient to reserved bed (simulated 2.0 min).",
            duration_min=2.0,
        )
    )

    total_min = sum(s.duration_min for s in steps)
    return HierarchicalPlan(
        goal=f"Serve {urgency} case '{patient_label}' using {amb.id} -> {hosp.id}",
        steps=steps,
        total_duration_min=total_min,
        valid=True,
        replanned=replanned,
        replan_reason=replan_reason,
        ambulance_id=amb.id,
        hospital_id=hosp.id,
        amb_to_patient_path=list(assignment.amb_to_patient_path),
        patient_to_hosp_path=list(assignment.patient_to_hosp_path),
    )


def _route_blocked_or_slower(
    graph: CityGraph, path: List[str], planned_cost: float
) -> Tuple[bool, str]:
    if not path:
        return True, "Original route is empty."
    if graph.path_uses_blocked_road(path):
        blocked = []
        for u, v in zip(path, path[1:]):
            road = graph.get_road(u, v)
            if road and road.get("blocked", False):
                blocked.append(str(road["id"]))
        return True, f"Blocked road(s) on route: {', '.join(blocked) or 'missing edge'}."
    new_cost = graph.path_cost(path)
    if new_cost > planned_cost + 1e-6:
        return True, f"Traffic increased leg time from {planned_cost:.2f} to {new_cost:.2f} min."
    return False, ""


def replan_route(
    plan: HierarchicalPlan,
    graph: CityGraph,
    patient_label: str,
    patient_location: str,
    urgency: str,
    speciality: str,
    ambulance: Ambulance,
    hospital: Hospital,
) -> HierarchicalPlan:
    """Re-plan an existing dispatch plan if road blocks or traffic affect either leg."""
    orig_leg1_cost = next(
        (s.duration_min for s in plan.steps if s.phase == "go_to_patient"), math.inf
    )
    orig_leg2_cost = next(
        (s.duration_min for s in plan.steps if s.phase == "transport"), math.inf
    )

    leg1_changed, leg1_msg = _route_blocked_or_slower(
        graph, plan.amb_to_patient_path, orig_leg1_cost
    )
    leg2_changed, leg2_msg = _route_blocked_or_slower(
        graph, plan.patient_to_hosp_path, orig_leg2_cost
    )

    if not leg1_changed and not leg2_changed:
        return plan

    new_leg1 = a_star_search(graph, ambulance.location, patient_location)
    new_leg2 = a_star_search(graph, patient_location, hospital.location)
    reasons = [m for m in (leg1_msg, leg2_msg) if m]
    reason_text = " ".join(reasons)

    if not new_leg1.found or not new_leg2.found:
        blocked_steps = list(plan.steps)
        missing_legs = []
        if not new_leg1.found:
            missing_legs.append("ambulance -> patient")
        if not new_leg2.found:
            missing_legs.append("patient -> hospital")
        blocked_steps.append(
            PlanStep(
                "transport",
                "Re-plan failed: no open route",
                "blocked",
                f"Cannot reach along {', '.join(missing_legs)}. Manual action required.",
            )
        )
        return HierarchicalPlan(
            goal=plan.goal,
            steps=blocked_steps,
            total_duration_min=math.inf,
            valid=False,
            replanned=True,
            replan_reason=f"{reason_text} No open alternate route found.",
            ambulance_id=ambulance.id,
            hospital_id=hospital.id,
            amb_to_patient_path=new_leg1.path,
            patient_to_hosp_path=new_leg2.path,
        )

    fake_assignment = CSPAssignmentResult(
        request_id="REPLAN",
        status="assigned",
        ambulance=ambulance,
        hospital=hospital,
        amb_to_patient_path=new_leg1.path,
        patient_to_hosp_path=new_leg2.path,
        amb_to_patient_cost=new_leg1.cost,
        patient_to_hosp_cost=new_leg2.cost,
        total_cost=new_leg1.cost + new_leg2.cost,
    )
    updated = build_plan(
        patient_label=patient_label,
        urgency=urgency,
        speciality=speciality,
        assignment=fake_assignment,
        replanned=True,
        replan_reason=f"Re-planned because: {reason_text}",
    )
    assert updated is not None
    return updated
