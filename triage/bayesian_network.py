"""Bayesian network with likelihood weighting written in plain Python.

Syllabus module: Module VIII — Reasoning Under Uncertainty.
DAG structure:
    age_group -> condition -> {symptom nodes}
Conditions modeled: cardiac, stroke, trauma, respiratory.
Inference uses approximate sampling (likelihood weighting) with a fixed seed
so the exact same input always returns the exact same probabilities.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, Iterable, List

CONDITIONS: List[str] = ["cardiac", "stroke", "trauma", "respiratory"]

# P(age_group)
AGE_PRIOR: Dict[str, float] = {
    "child": 0.20,
    "adult": 0.50,
    "elderly": 0.30,
}

# P(condition | age_group) — simulated educational priors
CONDITION_CPT: Dict[str, Dict[str, float]] = {
    "child": {"cardiac": 0.05, "stroke": 0.05, "trauma": 0.50, "respiratory": 0.40},
    "adult": {"cardiac": 0.25, "stroke": 0.15, "trauma": 0.35, "respiratory": 0.25},
    "elderly": {"cardiac": 0.35, "stroke": 0.30, "trauma": 0.15, "respiratory": 0.20},
}

# P(symptom = True | condition) — simulated likelihoods
SYMPTOM_CPT: Dict[str, Dict[str, float]] = {
    "chest_pain": {"cardiac": 0.85, "stroke": 0.05, "trauma": 0.10, "respiratory": 0.20},
    "sweating": {"cardiac": 0.65, "stroke": 0.10, "trauma": 0.15, "respiratory": 0.20},
    "shortness_of_breath": {
        "cardiac": 0.60,
        "stroke": 0.10,
        "trauma": 0.15,
        "respiratory": 0.85,
    },
    "face_drooping": {"cardiac": 0.02, "stroke": 0.80, "trauma": 0.05, "respiratory": 0.02},
    "arm_weakness": {"cardiac": 0.08, "stroke": 0.80, "trauma": 0.12, "respiratory": 0.02},
    "slurred_speech": {"cardiac": 0.03, "stroke": 0.78, "trauma": 0.08, "respiratory": 0.03},
    "head_injury": {"cardiac": 0.03, "stroke": 0.08, "trauma": 0.72, "respiratory": 0.02},
    "suspected_fracture": {
        "cardiac": 0.01,
        "stroke": 0.02,
        "trauma": 0.75,
        "respiratory": 0.01,
    },
    "deep_cut": {"cardiac": 0.01, "stroke": 0.01, "trauma": 0.70, "respiratory": 0.01},
    "severe_bleeding": {"cardiac": 0.01, "stroke": 0.02, "trauma": 0.78, "respiratory": 0.01},
    "severe_wheezing": {"cardiac": 0.12, "stroke": 0.02, "trauma": 0.02, "respiratory": 0.85},
    "choking": {"cardiac": 0.03, "stroke": 0.02, "trauma": 0.05, "respiratory": 0.82},
    "not_breathing": {"cardiac": 0.35, "stroke": 0.08, "trauma": 0.12, "respiratory": 0.65},
    "unconscious": {"cardiac": 0.30, "stroke": 0.30, "trauma": 0.35, "respiratory": 0.25},
    "dizziness": {"cardiac": 0.35, "stroke": 0.45, "trauma": 0.25, "respiratory": 0.25},
    "nausea": {"cardiac": 0.30, "stroke": 0.20, "trauma": 0.12, "respiratory": 0.10},
}


@dataclass
class BayesResult:
    """Posterior probabilities over likely emergency conditions."""

    likely_condition: str
    probabilities: Dict[str, float]
    num_samples: int
    seed: int
    evidence_symptoms: List[str]


def _sample_categorical(rng: random.Random, dist: Dict[str, float]) -> str:
    r = rng.random()
    cumulative = 0.0
    last_key = ""
    for key, prob in dist.items():
        last_key = key
        cumulative += prob
        if r <= cumulative:
            return key
    return last_key


def likelihood_weighting(
    age_group: str,
    symptoms: Iterable[str],
    num_samples: int = 2000,
    seed: int = 42,
) -> BayesResult:
    """Approximate P(condition | age_group, observed symptoms) via likelihood weighting.

    Only observed (present) diagnostic symptoms in SYMPTOM_CPT are clamped as True
    evidence; unobserved symptoms are sampled away (no false-negative penalty on
    partial user checklists).
    """
    if age_group not in AGE_PRIOR:
        raise ValueError(f"Unknown age_group: {age_group}")

    rng = random.Random(seed)
    observed = sorted(s for s in set(symptoms) if s in SYMPTOM_CPT)
    weights: Dict[str, float] = {cond: 0.0 for cond in CONDITIONS}

    for _ in range(num_samples):
        # 1. Age is clamped as evidence
        sample_weight = AGE_PRIOR[age_group]
        # 2. Sample condition from P(condition | age_group)
        condition = _sample_categorical(rng, CONDITION_CPT[age_group])
        # 3. Multiply sample weight by P(symptom = True | condition) for each observed symptom
        for sym in observed:
            sample_weight *= SYMPTOM_CPT[sym][condition]
        weights[condition] += sample_weight

    total_weight = sum(weights.values())
    if total_weight <= 0.0:
        probs = {cond: round(1.0 / len(CONDITIONS), 4) for cond in CONDITIONS}
    else:
        probs = {cond: round(weights[cond] / total_weight, 4) for cond in CONDITIONS}

    likely = max(CONDITIONS, key=lambda c: (probs[c], -CONDITIONS.index(c)))
    return BayesResult(
        likely_condition=likely,
        probabilities=probs,
        num_samples=num_samples,
        seed=seed,
        evidence_symptoms=observed,
    )
