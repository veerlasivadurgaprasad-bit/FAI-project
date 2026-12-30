# Viva Questions & Answers

> **Simulation for learning. Not for real emergencies.**

### 1. What kind of intelligent agent is AI Ambulance?
A **goal-based agent** (Module I). It combines percepts (patient symptoms, location, live traffic/blocks, ambulance status, hospital beds) to select actions achieving its goal: getting a suitable ambulance to the patient and to an appropriate hospital as fast as possible while obeying safety and resource constraints.

### 2. Why is NetworkX allowed, and what is it NOT allowed to do?
NetworkX (`CityGraph.graph`) only **stores** junctions (nodes) and roads (edges with distance, speed, traffic, blocked flag). All path-finding algorithms (`BFS`, `UCS`, `DLS`, `IDS`, `Greedy`, `A*`, `Hill Climbing`, `Beam`) are written from scratch in plain Python in `search/`.

### 3. Why does A\* always match Uniform Cost Search (UCS) here?
Because our heuristic is **admissible** (and consistent):
`h(n) = (straight_line_distance_km / max_speed_kmh) * 60.0` (in minutes).
Every road in `city.json` is at least as long as the straight line between its endpoints, every road speed is `<= max_speed_kmh`, and `traffic_factor >= 1.0`. So `h(n)` never overestimates the true travel time.

### 4. Why does BFS pick a different route than A\* or UCS?
BFS ignores travel time (edge weights) and minimizes only the **number of road hops**. A\* and UCS minimize **actual travel time**, so they prefer faster arterial roads (`60 km/h`) over slower local streets (`35 km/h`) even with an extra hop.

### 5. Why can Hill Climbing fail even when a route exists?
Hill Climbing is a greedy local search: it only moves to an unvisited neighbor with a strictly **smaller** `h(n)`. If a blocked road or detour forces the route briefly farther from the goal before turning toward it, Hill Climbing stops and honestly reports `"Stuck in local minimum"`.

### 6. What is the difference between DLS and IDS?
DLS (Depth-Limited Search) stops exploring beyond a fixed hop limit (e.g., `8`), so it can miss goals deeper than `8`. IDS (Iterative Deepening Search) repeats DLS for limits `0, 1, 2, ...` up to `max_depth`, guaranteeing the fewest-hops path like BFS while using much less memory.

### 7. What are the variables, domains, and constraints in your CSP (Module IV)?
- **Variables:** Assigned ambulance and assigned hospital for each patient request.
- **Domains:** Free ambulances in `ambulances.json` and hospitals with free beds in `hospitals.json`.
- **Hard constraints:** Ambulance is `free` and suitable (`ALS` for Critical/High/cardiac/stroke; `ALS` or `BLS` otherwise); one patient per ambulance; hospital has the needed speciality (or emergency fallback) and `free_beds > 0`; open A\* route exists for both legs.
- **Objective:** Choose the valid pair with lowest combined travel time.

### 8. How do you use constraint propagation?
First, **node consistency** filters out invalid ambulances (busy, wrong class, unreachable) and invalid hospitals (full, wrong speciality, unreachable) while logging each rejection reason. Second, in multi-patient batch dispatch, **forward checking** removes an assigned ambulance from remaining domains and decrements remaining hospital bed counts after each assignment.

### 9. Explain forward chaining vs backward chaining in your project.
- **Forward chaining** is **data-driven**: starts with observed patient facts (`symptom:chest_pain=True`, `age_group=elderly`) and repeatedly fires matching rules (`R01–R18`, `S01–S10`, `A01–A04`) to derive urgency, speciality, and ambulance class.
- **Backward chaining** is **goal-driven**: starts with a hypothesis like `("urgency", "Critical")` and recursively checks which rule and observed facts prove it, creating the `"Why this urgency?"` proof tree.

### 10. Why do you have both rules AND a decision tree for triage?
Rules enforce strict safety guarantees (especially danger signs). The entropy decision tree demonstrates supervised learning (Module IX) from data. Combining them with `final = max(rule_urgency, tree_urgency)` ensures a mistake by the tree can never downgrade a critical patient.

### 11. Why did you choose `criterion="entropy"` for the decision tree?
The syllabus specifies a decision tree using **information gain**. In scikit-learn, `criterion="entropy"` splits each node to maximize information gain (entropy reduction).

### 12. Why did `max_depth=15` outperform `max_depth=7` on `triage.csv`?
Because the synthetic labelling guide checks up to ~15 binary symptom conditions along nested `if/else` rules. Depth `7` underfit (`0.67` accuracy), whereas depth `15` matched both train (`0.89`) and test (`0.89`) accuracy with no overfitting — right below the ~92% theoretical ceiling caused by 8% label noise.

### 13. Does 89% decision tree accuracy mean it is safe for real patients?
**No.** It is measured strictly on synthetic simulated data (`triage.csv`) and says **nothing** about real medical accuracy.

### 14. How does your Bayesian network compute likely condition?
It models `age_group → condition → symptoms` over `cardiac`, `stroke`, `trauma`, and `respiratory`. Using plain-Python **likelihood weighting** (2,000 samples, fixed seed `42`), it clamps observed symptoms as evidence, multiplies each sample's weight by `P(symptom = True | condition)` and `P(age_group)`, samples `condition` from `P(condition | age_group)`, sums weights per condition, and normalizes to probabilities summing to `1.0`.

### 15. Why use a fixed random seed (`42`)?
So the same input and city state always produce the exact same data files, decision tree split, and Bayesian probabilities — fulfilling the reproducibility requirement and making grading/viva demos reliable.

### 16. What makes your planner "hierarchical" (Module VII)?
Instead of listing raw road turns directly, it decomposes the high-level goal `HandleEmergency` into four abstract tasks (`go_to_patient`, `stabilise`, `transport`, `handover`), each expanded into concrete sub-actions with simulated durations. If a road is blocked or congested, `replan_route` detects the affected leg and recomputes it with A\*.

### 17. What happens if all stroke hospitals are full?
The CSP relaxes only the speciality constraint and assigns the fastest reachable **emergency-capable** hospital with a free bed, returning status `"assigned_with_warning"` and displaying a prominent warning banner.

### 18. How is the LLM kept safe?
It is completely optional (offline checklist works with no API key), never receives patient names, only returns symptom IDs validated against the fixed 19-item `SYMPTOM_IDS` list (dropping anything else), requires user confirmation in the UI, and never makes triage, assignment, or routing decisions.
