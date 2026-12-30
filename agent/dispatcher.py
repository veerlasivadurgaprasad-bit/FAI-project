"""Goal-based AI Ambulance Dispatcher Agent connecting all syllabus modules.

Syllabus module: Module I — Intelligent Agents (Goal-Based Agent).
Pipeline per patient case:
    Input -> Triage (Modules V, VI, VIII, IX)
          -> Assignment CSP (Module IV)
          -> Route Search with A* (Module III)
          -> Hierarchical Plan (Module VII)
          -> Honest Explanation Trace
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable, List, Optional

from assignment import (
    Ambulance,
    CSPAssignmentResult,
    DispatchRequest,
    Hospital,
    load_ambulances,
    load_hospitals,
    solve_assignment,
    solve_batch_assignment,
)
from knowledge.rules import URGENCY_RANK
from planning import HierarchicalPlan, build_plan, replan_route
from search import CityGraph, load_city_graph
from triage import TriageAssessment, TriageTreeModel, assess_triage, get_triage_tree


@dataclass
class PatientCase:
    """User-submitted emergency case inside the simulated city."""

    request_id: str
    patient_label: str
    location: str
    age_group: str
    symptoms: List[str]


@dataclass
class DispatchOutcome:
    """End-to-end result and explanation for one dispatched (or queued) patient."""

    case: PatientCase
    triage: TriageAssessment
    assignment: CSPAssignmentResult
    plan: Optional[HierarchicalPlan]
    reasons: List[str] = field(default_factory=list)
    elapsed_ms: float = 0.0


class DispatcherAgent:
    """Goal-based agent managing the simulated city, fleet, hospitals, and queue."""

    def __init__(
        self,
        graph: Optional[CityGraph] = None,
        ambulances: Optional[List[Ambulance]] = None,
        hospitals: Optional[List[Hospital]] = None,
        tree_model: Optional[TriageTreeModel] = None,
    ) -> None:
        self.graph: CityGraph = graph if graph is not None else load_city_graph()
        self.ambulances: List[Ambulance] = (
            ambulances if ambulances is not None else load_ambulances()
        )
        self.hospitals: List[Hospital] = (
            hospitals if hospitals is not None else load_hospitals()
        )
        self.tree_model: TriageTreeModel = (
            tree_model if tree_model is not None else get_triage_tree()
        )
        self.active_dispatches: List[DispatchOutcome] = []
        self.priority_queue: List[DispatchOutcome] = []

    def reset_city(self) -> None:
        """Restore default road network, free ambulances, bed counts, and logs."""
        self.graph = load_city_graph()
        self.ambulances = load_ambulances()
        self.hospitals = load_hospitals()
        self.active_dispatches.clear()
        self.priority_queue.clear()

    def _reserve(self, assignment: CSPAssignmentResult) -> None:
        if assignment.ambulance is not None:
            for amb in self.ambulances:
                if amb.id == assignment.ambulance.id:
                    amb.status = "busy"
                    break
        if assignment.hospital is not None:
            for hosp in self.hospitals:
                if hosp.id == assignment.hospital.id and hosp.free_beds > 0:
                    hosp.free_beds -= 1
                    break

    def _sort_queue(self) -> None:
        self.priority_queue.sort(
            key=lambda o: (-URGENCY_RANK.get(o.triage.final_urgency, 0), o.case.request_id)
        )

    def dispatch(
        self, case: PatientCase, reserve_resources: bool = True
    ) -> DispatchOutcome:
        """Run full end-to-end triage, CSP assignment, A* routing, and planning."""
        t0 = time.perf_counter()
        triage_res = assess_triage(
            case.age_group, case.symptoms, tree_model=self.tree_model
        )
        req = DispatchRequest(
            request_id=case.request_id,
            patient_label=case.patient_label,
            location=case.location,
            urgency=triage_res.final_urgency,
            required_ambulance=triage_res.required_ambulance,
            required_speciality=triage_res.required_speciality,
        )
        assignment = solve_assignment(req, self.graph, self.ambulances, self.hospitals)
        plan = build_plan(
            patient_label=case.patient_label,
            urgency=triage_res.final_urgency,
            speciality=triage_res.required_speciality,
            assignment=assignment,
        )

        reasons = list(triage_res.reasons) + list(assignment.reasons)
        if plan is not None:
            reasons.append(
                f"Hierarchical plan created ({len(plan.steps)} steps, "
                f"total simulated duration {plan.total_duration_min:.2f} min)."
            )

        outcome = DispatchOutcome(
            case=case,
            triage=triage_res,
            assignment=assignment,
            plan=plan,
            reasons=reasons,
            elapsed_ms=(time.perf_counter() - t0) * 1000,
        )

        if reserve_resources:
            if assignment.status in ("assigned", "assigned_with_warning"):
                self._reserve(assignment)
                self.active_dispatches.append(outcome)
            elif assignment.status == "queued":
                self.priority_queue.append(outcome)
                self._sort_queue()

        return outcome

    def dispatch_batch(
        self, cases: Iterable[PatientCase], reserve_resources: bool = True
    ) -> List[DispatchOutcome]:
        """Triage all cases, then dispatch most urgent first with batch CSP."""
        t0 = time.perf_counter()
        triaged = []
        for case in cases:
            tr = assess_triage(case.age_group, case.symptoms, tree_model=self.tree_model)
            req = DispatchRequest(
                request_id=case.request_id,
                patient_label=case.patient_label,
                location=case.location,
                urgency=tr.final_urgency,
                required_ambulance=tr.required_ambulance,
                required_speciality=tr.required_speciality,
            )
            triaged.append((case, tr, req))

        case_map = {case.request_id: (case, tr) for case, tr, _req in triaged}
        requests = [req for _case, _tr, req in triaged]
        assignments = solve_batch_assignment(
            requests, self.graph, self.ambulances, self.hospitals
        )

        outcomes: List[DispatchOutcome] = []
        elapsed_each = ((time.perf_counter() - t0) * 1000) / max(1, len(assignments))
        for asn in assignments:
            case, tr = case_map[asn.request_id]
            plan = build_plan(
                patient_label=case.patient_label,
                urgency=tr.final_urgency,
                speciality=tr.required_speciality,
                assignment=asn,
            )
            reasons = list(tr.reasons) + list(asn.reasons)
            if plan is not None:
                reasons.append(
                    f"Batch dispatch order served by urgency ({tr.final_urgency})."
                )
            outcome = DispatchOutcome(
                case=case,
                triage=tr,
                assignment=asn,
                plan=plan,
                reasons=reasons,
                elapsed_ms=elapsed_each,
            )
            if reserve_resources:
                if asn.status in ("assigned", "assigned_with_warning"):
                    self._reserve(asn)
                    self.active_dispatches.append(outcome)
                elif asn.status == "queued":
                    self.priority_queue.append(outcome)
                    self._sort_queue()
            outcomes.append(outcome)

        return outcomes

    def replan_outcome(self, outcome: DispatchOutcome) -> DispatchOutcome:
        """Re-plan an existing dispatch after road blocks or traffic changes."""
        if (
            outcome.plan is None
            or outcome.assignment.ambulance is None
            or outcome.assignment.hospital is None
        ):
            return outcome

        new_plan = replan_route(
            plan=outcome.plan,
            graph=self.graph,
            patient_label=outcome.case.patient_label,
            patient_location=outcome.case.location,
            urgency=outcome.triage.final_urgency,
            speciality=outcome.triage.required_speciality,
            ambulance=outcome.assignment.ambulance,
            hospital=outcome.assignment.hospital,
        )
        if not new_plan.replanned:
            return outcome

        outcome.plan = new_plan
        outcome.assignment.amb_to_patient_path = new_plan.amb_to_patient_path
        outcome.assignment.patient_to_hosp_path = new_plan.patient_to_hosp_path
        if new_plan.valid:
            outcome.assignment.amb_to_patient_cost = self.graph.path_cost(
                new_plan.amb_to_patient_path
            )
            outcome.assignment.patient_to_hosp_cost = self.graph.path_cost(
                new_plan.patient_to_hosp_path
            )
            outcome.assignment.total_cost = (
                outcome.assignment.amb_to_patient_cost
                + outcome.assignment.patient_to_hosp_cost
            )
            outcome.reasons.append(new_plan.replan_reason)
        else:
            outcome.assignment.status = "manual_action"
            outcome.assignment.message = new_plan.replan_reason
            outcome.reasons.append(new_plan.replan_reason)
        return outcome

    def get_ambulance(self, amb_id: str) -> Optional[Ambulance]:
        for a in self.ambulances:
            if a.id == amb_id:
                return a
        return None

    def get_hospital(self, hosp_id: str) -> Optional[Hospital]:
        for h in self.hospitals:
            if h.id == hosp_id:
                return h
        return None

    def set_ambulance_status(self, amb_id: str, status: str) -> None:
        if status not in ("free", "busy"):
            raise ValueError("Status must be 'free' or 'busy'.")
        amb = self.get_ambulance(amb_id)
        if amb is None:
            raise KeyError(f"Unknown ambulance ID: {amb_id}")
        amb.status = status

    def set_hospital_beds(self, hosp_id: str, free_beds: int) -> None:
        hosp = self.get_hospital(hosp_id)
        if hosp is None:
            raise KeyError(f"Unknown hospital ID: {hosp_id}")
        hosp.free_beds = max(0, min(hosp.total_beds, int(free_beds)))
