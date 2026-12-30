"""Combined safety-first triage service joining Modules V, VI, VIII, and IX.

Final urgency is ALWAYS the higher of the rule result (forward chaining) and
the learned decision tree result. Danger signs are always Critical.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

from knowledge.ontology import get_danger_signs, get_symptom_display_name
from knowledge.rules import Rule, higher_urgency
from triage.bayesian_network import BayesResult, likelihood_weighting
from triage.chaining import (
    ProofNode,
    backward_chain,
    facts_from_patient,
    format_proof,
    forward_chain,
)
from triage.decision_tree import TreePrediction, TriageTreeModel, get_triage_tree


@dataclass
class TriageAssessment:
    """Complete explainable triage decision for a single patient case."""

    age_group: str
    symptoms: List[str]
    final_urgency: str
    rule_urgency: str
    tree_urgency: str
    required_speciality: str
    required_ambulance: str
    danger_signs_present: List[str]
    fired_rules: List[Rule]
    proof: ProofNode
    proof_lines: List[str]
    tree_prediction: TreePrediction
    bayes_result: BayesResult
    reasons: List[str]


def assess_triage(
    age_group: str,
    symptoms: Iterable[str],
    tree_model: Optional[TriageTreeModel] = None,
    num_samples: int = 2000,
    seed: int = 42,
) -> TriageAssessment:
    """Run ontology, rules, backward proof, decision tree, and Bayes net."""
    clean_symptoms = sorted(set(symptoms))
    danger_present = sorted(set(clean_symptoms) & get_danger_signs())

    # 1. Forward chaining (Module V)
    initial_facts = facts_from_patient(age_group, clean_symptoms)
    fc = forward_chain(initial_facts)

    # 2. Decision tree with entropy (Module IX)
    model = tree_model or get_triage_tree()
    tree_pred = model.predict(age_group, clean_symptoms)

    # 3. Safety-first combination
    final_urgency = higher_urgency(fc.rule_urgency, tree_pred.urgency)
    if danger_present:
        final_urgency = "Critical"

    # 4. Backward chaining proof for "why this urgency?" (Module V)
    proof = backward_chain(("urgency", fc.rule_urgency), initial_facts)
    proof_lines = format_proof(proof)

    # 5. Bayesian network likelihood weighting (Module VIII)
    bayes = likelihood_weighting(age_group, clean_symptoms, num_samples=num_samples, seed=seed)

    # 6. Ambulance suitability: ALS for Critical/High or stroke/cardiac rules
    required_ambulance = fc.required_ambulance
    if final_urgency in ("Critical", "High"):
        required_ambulance = "ALS"

    # 7. Honest reasons directly from what executed
    reasons: List[str] = []
    if danger_present:
        labels = ", ".join(get_symptom_display_name(s) for s in danger_present)
        reasons.append(f"Safety override: danger sign(s) detected ({labels}) -> Critical.")
    reasons.append(f"Forward chaining rule urgency: {fc.rule_urgency} ({len(fc.fired_rules)} rule(s) fired).")
    reasons.append(f"Entropy decision tree urgency: {tree_pred.urgency}.")
    if final_urgency == tree_pred.urgency and final_urgency != fc.rule_urgency:
        reasons.append("Safety-first rule took the higher urgency from the decision tree.")
    else:
        reasons.append(f"Final urgency chosen: {final_urgency} (higher of rules and tree).")
    reasons.append(
        f"Bayesian network top likely condition: {bayes.likely_condition} "
        f"({bayes.probabilities[bayes.likely_condition]:.0%}, {bayes.num_samples} samples, seed={bayes.seed})."
    )
    reasons.append(f"Required hospital speciality: {fc.required_speciality}.")
    reasons.append(f"Required ambulance class: {required_ambulance}.")

    return TriageAssessment(
        age_group=age_group,
        symptoms=clean_symptoms,
        final_urgency=final_urgency,
        rule_urgency=fc.rule_urgency,
        tree_urgency=tree_pred.urgency,
        required_speciality=fc.required_speciality,
        required_ambulance=required_ambulance,
        danger_signs_present=danger_present,
        fired_rules=fc.fired_rules,
        proof=proof,
        proof_lines=proof_lines,
        tree_prediction=tree_pred,
        bayes_result=bayes,
        reasons=reasons,
    )
