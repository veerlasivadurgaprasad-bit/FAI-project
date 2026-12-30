"""Forward and backward chaining inference engines written in plain Python.

Syllabus module: Module V — Logical Inference.
- Forward chaining starts from patient facts and fires matching rules to reach urgency,
  ambulance class, and needed speciality.
- Backward chaining starts from a goal (e.g., ("urgency", "Critical")) and works
  backwards through rules to explain WHY that urgency holds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from knowledge.ontology import get_danger_signs, get_symptom_display_name
from knowledge.rules import RULES, Rule, higher_urgency

STROKE_SIGNS = {"face_drooping", "arm_weakness", "slurred_speech"}


@dataclass
class ForwardChainResult:
    """Output of forward-chaining inference."""

    derived_facts: Dict[str, Any]
    fired_rules: List[Rule]
    rule_urgency: str
    required_speciality: str
    required_ambulance: str


@dataclass
class ProofNode:
    """Tree node produced by backward chaining to explain a conclusion."""

    goal: Tuple[str, Any]
    proven: bool
    source: str  # "fact", "rule", or "unproven"
    rule_id: Optional[str] = None
    rule_description: Optional[str] = None
    children: List["ProofNode"] = field(default_factory=list)


def facts_from_patient(age_group: str, symptoms: Iterable[str]) -> Dict[str, Any]:
    """Convert raw patient age group and symptoms into initial logical facts."""
    sym_set = set(symptoms)
    danger_signs = get_danger_signs()
    stroke_hits = sym_set & STROKE_SIGNS

    facts: Dict[str, Any] = {
        "age_group": age_group,
        "has_danger_sign": bool(sym_set & danger_signs),
        "any_stroke_sign": len(stroke_hits) >= 1,
        "all_stroke_signs": STROKE_SIGNS.issubset(sym_set),
    }
    for sym in sym_set:
        facts[f"symptom:{sym}"] = True
    return facts


def _conditions_hold(rule: Rule, facts: Dict[str, Any]) -> bool:
    return all(facts.get(k) == v for k, v in rule.conditions)


def forward_chain(
    initial_facts: Dict[str, Any], rules: Optional[List[Rule]] = None
) -> ForwardChainResult:
    """Repeatedly fire rules whose conditions hold until no new facts appear.

    Urgency keeps the highest level derived by any fired rule.
    Speciality prioritizes stroke > cardiac > trauma > respiratory > general.
    Ambulance type upgrades to ALS if any rule demands ALS.
    """
    kb_rules = rules if rules is not None else RULES
    facts = dict(initial_facts)
    fired: List[Rule] = []
    fired_ids: Set[str] = set()

    urgency_candidates: List[str] = []
    speciality_candidates: List[str] = []
    ambulance_candidates: List[str] = []

    changed = True
    while changed:
        changed = False
        for rule in kb_rules:
            if rule.id in fired_ids:
                continue
            if not _conditions_hold(rule, facts):
                continue

            fired.append(rule)
            fired_ids.add(rule.id)
            key, val = rule.conclusion

            if key == "urgency":
                urgency_candidates.append(str(val))
                current = facts.get("urgency")
                best = val if current is None else higher_urgency(str(current), str(val))
                if facts.get("urgency") != best:
                    facts["urgency"] = best
                    changed = True
            elif key == "speciality":
                speciality_candidates.append(str(val))
                if "speciality" not in facts:
                    facts["speciality"] = val
                    changed = True
            elif key == "ambulance_type":
                ambulance_candidates.append(str(val))
                if facts.get("ambulance_type") != "ALS":
                    facts["ambulance_type"] = val
                    changed = True
            else:
                if facts.get(key) != val:
                    facts[key] = val
                    changed = True

    # Resolve final rule-based outputs deterministically
    rule_urgency = "Low"
    for level in urgency_candidates:
        rule_urgency = higher_urgency(rule_urgency, level)
    facts["urgency"] = rule_urgency

    # Priority order for speciality when multiple symptoms overlap
    spec_priority = ["stroke", "cardiac", "trauma", "respiratory", "general"]
    required_speciality = "general"
    for spec in spec_priority:
        if spec in speciality_candidates:
            required_speciality = spec
            break
    facts["speciality"] = required_speciality

    required_ambulance = "ALS" if "ALS" in ambulance_candidates else "BLS"
    facts["ambulance_type"] = required_ambulance

    return ForwardChainResult(
        derived_facts=facts,
        fired_rules=fired,
        rule_urgency=rule_urgency,
        required_speciality=required_speciality,
        required_ambulance=required_ambulance,
    )


def backward_chain(
    goal: Tuple[str, Any],
    initial_facts: Dict[str, Any],
    rules: Optional[List[Rule]] = None,
    _visited: Optional[Set[Tuple[str, Any]]] = None,
) -> ProofNode:
    """Prove `goal` backwards from rules and return a ProofNode explanation tree."""
    kb_rules = rules if rules is not None else RULES
    visited = set() if _visited is None else set(_visited)

    key, expected = goal
    # Base case: already directly known as an observed fact
    if initial_facts.get(key) == expected:
        return ProofNode(goal=goal, proven=True, source="fact")

    # Guard against circular rule chains
    if goal in visited:
        return ProofNode(goal=goal, proven=False, source="unproven")
    visited.add(goal)

    # Try every rule that concludes this goal
    for rule in kb_rules:
        if rule.conclusion != goal:
            continue
        children: List[ProofNode] = []
        all_ok = True
        for cond in rule.conditions:
            child = backward_chain(cond, initial_facts, kb_rules, visited)
            children.append(child)
            if not child.proven:
                all_ok = False
                break
        if all_ok:
            return ProofNode(
                goal=goal,
                proven=True,
                source="rule",
                rule_id=rule.id,
                rule_description=rule.description,
                children=children,
            )

    return ProofNode(goal=goal, proven=False, source="unproven")


def _format_fact(goal: Tuple[str, Any]) -> str:
    key, value = goal
    if key.startswith("symptom:"):
        sym = key.split(":", 1)[1]
        return f"Symptom present: {get_symptom_display_name(sym)}"
    if key == "has_danger_sign":
        return "A danger sign is present (ontology: DangerSymptom)"
    if key == "any_stroke_sign":
        return "At least one stroke sign is present"
    if key == "all_stroke_signs":
        return "All three stroke signs are present"
    return f"{key} = {value}"


def format_proof(node: ProofNode, indent: int = 0) -> List[str]:
    """Convert a ProofNode tree into readable explanation lines."""
    pad = "  " * indent
    if not node.proven:
        return [f"{pad}Could not prove: {_format_fact(node.goal)}"]
    if node.source == "fact":
        return [f"{pad}Fact: {_format_fact(node.goal)}"]

    lines = [
        f"{pad}Proven {_format_fact(node.goal)} by rule {node.rule_id}: {node.rule_description}"
    ]
    for child in node.children:
        lines.extend(format_proof(child, indent + 1))
    return lines
