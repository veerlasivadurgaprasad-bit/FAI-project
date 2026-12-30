# AI Ambulance Dispatcher (Simulated City)

> **Simulation for learning. Not for real emergencies.**

**"Our AI system helps send the right ambulance to the right patient and hospital as quickly as possible, using a simulated city."**

A college Artificial Intelligence course project built strictly from classical syllabus techniques (Modules I–X). All AI algorithms (search, forward/backward chaining, frames/ontology, CSP backtracking, hierarchical planning, and Bayesian likelihood weighting) are written in plain Python. The only ML library call is `sklearn.tree.DecisionTreeClassifier(criterion="entropy")`.

## Quick Start

```powershell
cd ai_ambulance
.\.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

If creating a fresh virtual environment from scratch:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python data/generate_data.py
streamlit run app.py
```

## Running Tests

```powershell
pytest tests -v
```

All 8 acceptance tests from the requirements are verified automatically inside `tests/`.

## Optional LLM Symptom Intake (Offline Safe)

The app works **100% offline** with no API key. If you want to test optional free-text symptom parsing:

1. Copy `.env.example` to `.env`.
2. Add your own `GEMINI_API_KEY` (never commit `.env`).
3. Only the symptom description text is sent — **never** the patient's name.
4. The LLM only suggests items from the fixed 19-symptom checklist; you must confirm them. It never decides urgency, ambulance, route, or hospital.

## Project Structure

```text
ai_ambulance/
  app.py                 # Streamlit interface (4 tabs)
  ui_map.py              # Interactive Plotly city map
  requirements.txt       # Pinned dependencies
  .env.example           # Template for optional Gemini API key
  data/                  # generate_data.py, city.json, ambulances.json, hospitals.json, triage.csv, README_data.md
  knowledge/             # ontology.py (frames/is_a), rules.py (IF-THEN rules)
  triage/                # chaining.py, decision_tree.py, bayesian_network.py, service.py
  search/                # graph.py, models.py, uninformed.py, informed.py, runner.py
  assignment/            # models.py, csp.py (backtracking + constraint propagation)
  planning/              # planner.py (HTN decomposition + re-planning)
  agent/                 # dispatcher.py (goal-based agent)
  llm/                   # symptom_parser.py (optional Gemini helper)
  tests/                 # Unit and acceptance tests across all phases
  docs/                  # PEAS & module mapping, ethics & limitations, viva Q&A
```

## Documentation

- [Streamlit Cloud Deployment Guide](DEPLOYMENT.md)
- [PEAS & Module Mapping (with Module X Healthcare Case Study)](docs/PEAS_and_Module_Mapping.md)
- [Ethics, Safety, and Honest Limitations](docs/Ethics_and_Limitations.md)
- [Viva Questions & Answers](docs/Viva_QA.md)
- [Simulated Data Labelling Guide](data/README_data.md)
