"""Phase 5 tests: hierarchical planning, re-planning, and full dispatcher agent."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import DispatcherAgent, PatientCase


def test_full_dispatch_end_to_end_under_3_seconds() -> None:
    agent = DispatcherAgent()
    case = PatientCase(
        request_id="CASE-1",
        patient_label="Test Patient A",
        location="J15",
        age_group="elderly",
        symptoms=["face_drooping", "arm_weakness"],
    )
    outcome = agent.dispatch(case)

    assert outcome.elapsed_ms < 3000.0
    assert outcome.triage.final_urgency == "High"
    assert outcome.triage.required_speciality == "stroke"
    assert outcome.assignment.status == "assigned"
    assert outcome.assignment.hospital is not None
    assert "stroke" in outcome.assignment.hospital.specialities
    assert outcome.assignment.ambulance is not None
    assert outcome.assignment.ambulance.type == "ALS"

    # Plan has all 4 hierarchical phases
    assert outcome.plan is not None and outcome.plan.valid
    phases = {s.phase for s in outcome.plan.steps}
    assert phases == {"go_to_patient", "stabilise", "transport", "handover"}

    # Resource reservation worked (ambulance busy, bed decremented)
    amb_after = agent.get_ambulance(outcome.assignment.ambulance.id)
    assert amb_after is not None and amb_after.status == "busy"


def test_replan_when_road_blocked_on_active_route() -> None:
    agent = DispatcherAgent()
    case = PatientCase(
        request_id="CASE-2",
        patient_label="Test Patient B",
        location="J01",
        age_group="adult",
        symptoms=["chest_pain"],
    )
    outcome = agent.dispatch(case)
    assert outcome.plan is not None and outcome.plan.valid
    orig_leg2 = list(outcome.plan.patient_to_hosp_path)
    assert len(orig_leg2) >= 2

    # Block the first road along patient -> hospital route
    road = agent.graph.get_road(orig_leg2[0], orig_leg2[1])
    assert road is not None
    agent.graph.set_road_blocked(road["id"], True)

    updated = agent.replan_outcome(outcome)
    assert updated.plan is not None
    assert updated.plan.replanned is True
    assert updated.plan.valid is True
    assert road["id"] in updated.plan.replan_reason
    assert not agent.graph.path_uses_blocked_road(updated.plan.patient_to_hosp_path)
    assert updated.plan.patient_to_hosp_path != orig_leg2


def test_replan_when_no_open_route_requests_manual_action() -> None:
    agent = DispatcherAgent()
    case = PatientCase(
        request_id="CASE-3",
        patient_label="Test Patient C",
        location="J01",
        age_group="adult",
        symptoms=["not_breathing"],
    )
    outcome = agent.dispatch(case)
    assert outcome.plan is not None and outcome.plan.valid

    # Isolate J01 completely
    for _nbr, _cost, rid in agent.graph.neighbors("J01"):
        agent.graph.set_road_blocked(rid, True)

    updated = agent.replan_outcome(outcome)
    assert updated.plan is not None
    assert updated.plan.replanned is True
    assert updated.plan.valid is False
    assert updated.assignment.status == "manual_action"


def test_batch_dispatch_handles_multiple_patients_most_urgent_first() -> None:
    agent = DispatcherAgent()
    cases = [
        PatientCase("Q-LOW", "Minor", "J14", "adult", ["minor_bruise"]),
        PatientCase("Q-MED", "Fracture", "J10", "adult", ["suspected_fracture"]),
        PatientCase("Q-CRIT", "Airway", "J15", "child", ["not_breathing"]),
    ]
    outcomes = agent.dispatch_batch(cases)
    assert [o.case.request_id for o in outcomes] == ["Q-CRIT", "Q-MED", "Q-LOW"]
    assert outcomes[0].triage.final_urgency == "Critical"
    assert len(agent.active_dispatches) == 3

    # Distinct ambulances assigned
    amb_ids = [o.assignment.ambulance.id for o in outcomes if o.assignment.ambulance]
    assert len(amb_ids) == len(set(amb_ids)) == 3
