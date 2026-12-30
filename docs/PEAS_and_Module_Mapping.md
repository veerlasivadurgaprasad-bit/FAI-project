# PEAS Description & Syllabus Module Mapping

> **Simulation for learning. Not for real emergencies.**

## 1. Goal-Based Agent — PEAS Description

| Component | Description in AI Ambulance |
|-----------|-----------------------------|
| **Performance Measure** | Minimize combined travel time (`ambulance → patient + patient → hospital`), serve higher-urgency patients first, satisfy all hard constraints (free & suitable ambulance, speciality match, free bed, open route), never downgrade danger signs, and explain every decision accurately. |
| **Environment** | Simulated city road network (`city.json`: 30 junctions, 53 two-way roads, traffic multipliers, optional road blocks), 6 ambulances (`ALS`/`BLS`, free/busy), 5 hospitals (beds, specialities), incoming/waiting patient cases. Observable, static during one dispatch step, dynamic across user traffic/block updates, deterministic (fixed seed `42`). |
| **Actuators** | Output urgency level & proof, assign ambulance & hospital, compute/update route, reserve unit & hospital bed, place patient in urgency-ordered queue, emit warning or manual-action alert, render map & explanation panel. |
| **Sensors** | Patient intake form (label, junction, age group, symptom checklist), optional LLM-parsed symptom suggestions (confirmed by user), road graph state (traffic, blocked flags), live ambulance statuses and hospital bed counts. |

---

## 2. Syllabus Module Mapping

| Module | Topic | Implemented In | How It Is Used |
|--------|-------|----------------|---------------|
| **I** | Agents, PEAS, ethics, API key handling | `agent/dispatcher.py`, `llm/symptom_parser.py`, `docs/` | Goal-based dispatcher connecting every component; safe `.env` handling and offline fallback for optional Gemini symptom intake. |
| **II** | Uninformed search | `search/uninformed.py` | Plain-Python BFS (fewest hops), UCS (optimal travel time), DLS (`limit=8`), IDS (`max_depth=12`). |
| **III** | Informed search | `search/informed.py`, `search/graph.py` | Plain-Python A\* (live routing with admissible straight-line heuristic), Greedy Best-First, Hill Climbing, Beam Search (`k=3`). |
| **IV** | CSPs | `assignment/csp.py` | Node consistency + backtracking with forward checking to assign free/suitable ambulances and speciality-matched hospitals with beds. |
| **V** | Logical inference | `knowledge/rules.py`, `triage/chaining.py` | Forward chaining derives urgency, speciality, and ambulance class; backward chaining builds a proof tree answering "why this urgency?". |
| **VI** | Knowledge representation | `knowledge/ontology.py` | Frames with `is_a` inheritance for symptoms, `DangerSymptom`, specialities, and ambulance classes (`ALS is_a BLS`). |
| **VII** | Hierarchical planning | `planning/planner.py` | HTN-style decomposition (`go_to_patient → stabilise → transport → handover`) with dynamic re-planning on blocked/congested roads. |
| **VIII** | Uncertainty | `triage/bayesian_network.py` | Bayesian network (`age_group → condition → symptoms`) with plain-Python **likelihood weighting** (2,000 samples, fixed seed `42`). |
| **IX** | Learning | `triage/decision_tree.py`, `data/triage.csv` | scikit-learn `DecisionTreeClassifier(criterion="entropy")` trained on 500 synthetic rows (80/20 split, fixed seed `42`). |
| **X** | Applications (AI in Healthcare) | Case study below | Real-world parallels, human-in-the-loop safety, explainability, and limitations of AI-assisted triage & dispatch. |

**Deliberately excluded:** neural networks, deep learning, genetic algorithms, game playing (alpha-beta, MCTS), first-order resolution, reinforcement learning, CrewAI, LangGraph, RAG, and fine-tuning.

---

## 3. Module X Case Study: AI in Healthcare (Emergency Triage & Dispatch)

Emergency Medical Services (EMS) face time-critical allocation problems where delays directly affect patient survival. Modern decision-support research combines:
- **Deterministic safety protocols (rules/ontologies):** Guarantee known red-flag conditions (cardiac arrest, airway obstruction, severe bleeding) are never downgraded by statistical noise.
- **Interpretable ML & probabilistic models:** Decision trees and Bayesian networks help surface likely conditions and urgency scores that clinicians can inspect — unlike opaque black-box models.
- **Operations research / CSP + heuristic routing:** Balancing fleet availability, unit skill level (ALS vs BLS), hospital speciality readiness (stroke/trauma centers), bed capacity, and live traffic congestion.

**Key lesson applied in our project:** In high-stakes healthcare software, **AI should assist rather than replace human dispatchers**. That is why our system:
1. Enforces safety-first overrides (`max(rule, tree)` and mandatory `Critical` on danger signs).
2. Exposes every fired rule, backward-chaining proof, rejected resource constraint, and tree split path.
3. Explicitly escalates to **manual action** when beds or routes run out rather than silently guessing.
4. Restricts optional LLMs strictly to free-text extraction with mandatory human confirmation.
