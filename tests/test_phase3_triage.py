"""Phase 3 tests: ontology, rules, chaining, decision tree, and Bayesian network."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from knowledge import (
    AGE_GROUPS,
    URGENCY_RANK,
    ambulance_can_handle,
    get_danger_signs,
    get_slot,
    is_a,
)
from triage import (
    assess_triage,
    backward_chain,
    facts_from_patient,
    format_proof,
    forward_chain,
    get_triage_tree,
    likelihood_weighting,
)


def test_ontology_inheritance_and_slots() -> None:
    assert is_a("not_breathing", "DangerSymptom")
    assert is_a("not_breathing", "Symptom")
    assert is_a("not_breathing", "Entity")
    assert is_a("ALS", "BLS")
    assert not is_a("mild_pain", "DangerSymptom")
    assert get_slot("unconscious", "is_danger_sign") is True
    assert get_slot("face_drooping", "speciality") == "stroke"
    assert ambulance_can_handle("ALS", "Critical") is True
    assert ambulance_can_handle("BLS", "Critical") is False
    assert get_danger_signs() == {"not_breathing", "unconscious", "severe_bleeding"}


def test_not_breathing_is_always_critical() -> None:
    """Acceptance test 3: 'not_breathing' is always Critical."""
    for age in AGE_GROUPS:
        res = assess_triage(age, ["not_breathing"])
        assert res.final_urgency == "Critical"
        assert res.required_ambulance == "ALS"

        mixed = assess_triage(age, ["not_breathing", "minor_bruise", "mild_pain"])
        assert mixed.final_urgency == "Critical"

    # Check other danger signs too
    for sign in ["unconscious", "severe_bleeding"]:
        assert assess_triage("adult", [sign]).final_urgency == "Critical"


def test_forward_and_backward_chaining() -> None:
    facts = facts_from_patient("adult", ["chest_pain", "shortness_of_breath"])
    fc = forward_chain(facts)
    assert fc.rule_urgency == "Critical"
    assert fc.required_speciality == "cardiac"
    assert fc.required_ambulance == "ALS"
    assert any(r.id == "R03" for r in fc.fired_rules)

    proof = backward_chain(("urgency", "Critical"), facts)
    assert proof.proven is True
    assert proof.rule_id == "R03"
    lines = format_proof(proof)
    assert any("R03" in line for line in lines)

    # Stroke mapping check
    stroke_facts = facts_from_patient("elderly", ["face_drooping", "arm_weakness"])
    stroke_fc = forward_chain(stroke_facts)
    assert stroke_fc.rule_urgency == "High"
    assert stroke_fc.required_speciality == "stroke"
    assert stroke_fc.required_ambulance == "ALS"


def test_backward_chain_cannot_prove_unmatched_goal() -> None:
    facts = facts_from_patient("adult", ["minor_bruise"])
    proof = backward_chain(("urgency", "Critical"), facts)
    assert proof.proven is False
    assert proof.source == "unproven"


def test_decision_tree_uses_entropy_and_disclaimer() -> None:
    tree = get_triage_tree()
    assert tree.model.criterion == "entropy"
    assert tree.train_size == 400
    assert tree.test_size == 100
    assert tree.accuracy >= 0.80, f"Unexpectedly low synthetic accuracy: {tree.accuracy}"
    assert "nothing about real medical accuracy" in tree.disclaimer.lower()

    pred = tree.predict("adult", ["not_breathing"])
    assert pred.urgency == "Critical"
    assert math.isclose(sum(pred.probabilities.values()), 1.0, abs_tol=1e-2)
    assert len(pred.decision_path) >= 1


def test_bayesian_network_likelihood_weighting() -> None:
    cases = [
        ("elderly", ["chest_pain", "sweating"], "cardiac"),
        ("elderly", ["face_drooping", "slurred_speech"], "stroke"),
        ("adult", ["head_injury", "suspected_fracture"], "trauma"),
        ("child", ["severe_wheezing", "shortness_of_breath"], "respiratory"),
    ]
    for age, syms, expected in cases:
        res = likelihood_weighting(age, syms, num_samples=2000, seed=42)
        assert res.likely_condition == expected, (
            f"Expected {expected} for {syms}, got {res.likely_condition} ({res.probabilities})"
        )
        assert math.isclose(sum(res.probabilities.values()), 1.0, abs_tol=1e-2)

    # Reproducibility with fixed seed
    r1 = likelihood_weighting("adult", ["chest_pain", "dizziness"], num_samples=1500, seed=42)
    r2 = likelihood_weighting("adult", ["chest_pain", "dizziness"], num_samples=1500, seed=42)
    assert r1.probabilities == r2.probabilities


def test_safety_first_takes_higher_of_rules_and_tree() -> None:
    cases = [
        ("adult", ["minor_bruise"]),
        ("child", ["high_fever"]),
        ("adult", ["suspected_fracture"]),
        ("elderly", ["face_drooping", "arm_weakness", "slurred_speech"]),
        ("adult", ["chest_pain"]),
        ("adult", ["severe_bleeding"]),
    ]
    for age, syms in cases:
        res = assess_triage(age, syms)
        assert URGENCY_RANK[res.final_urgency] >= URGENCY_RANK[res.rule_urgency]
        assert URGENCY_RANK[res.final_urgency] >= URGENCY_RANK[res.tree_urgency]
        assert len(res.reasons) >= 4
