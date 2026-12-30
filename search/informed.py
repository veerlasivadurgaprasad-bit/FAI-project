"""Informed search algorithms written from scratch in plain Python.

Syllabus module: Module III — Informed (Heuristic) Search Strategies.
Includes:
- A* Search — optimal using f(n) = g(n) + h(n) with admissible heuristic
- Greedy Best-First Search — expands smallest h(n) only (fast, not optimal)
- Hill Climbing — local greedy move lowering h(n) (can get stuck in local minima)
- Beam Search — keeps only the best k frontier paths by h(n) per level
"""

from __future__ import annotations

import heapq
import math
import time
from typing import Dict, List, Set, Tuple

from search.graph import CityGraph
from search.models import SearchResult


def _validate_nodes(graph: CityGraph, start: str, goal: str) -> None:
    if start not in graph.graph:
        raise ValueError(f"Unknown start junction: {start}")
    if goal not in graph.graph:
        raise ValueError(f"Unknown goal junction: {goal}")


def a_star_search(graph: CityGraph, start: str, goal: str) -> SearchResult:
    """A* Search: optimal lowest travel time using f(n) = g(n) + h(n)."""
    _validate_nodes(graph, start, goal)
    t0 = time.perf_counter()

    if start == goal:
        return SearchResult("A*", [start], 0.0, 0, (time.perf_counter() - t0) * 1000, True)

    # Heap items: (f_cost, h_cost, tie_breaker, node, g_cost, path)
    h_start = graph.heuristic(start, goal)
    counter = 0
    heap: List[Tuple[float, float, int, str, float, List[str]]] = [
        (h_start, h_start, counter, start, 0.0, [start])
    ]
    best_g: Dict[str, float] = {start: 0.0}
    expanded = 0

    while heap:
        _f, _h, _idx, node, g_cost, path = heapq.heappop(heap)
        if g_cost > best_g.get(node, math.inf) + 1e-12:
            continue

        expanded += 1
        if node == goal:
            elapsed = (time.perf_counter() - t0) * 1000
            return SearchResult(
                "A*", path, g_cost, expanded, elapsed, True, "Optimal (admissible heuristic)"
            )

        for nbr, edge_time, _road_id in graph.neighbors(node):
            tentative_g = g_cost + edge_time
            if tentative_g + 1e-12 < best_g.get(nbr, math.inf):
                best_g[nbr] = tentative_g
                h_nbr = graph.heuristic(nbr, goal)
                f_nbr = tentative_g + h_nbr
                counter += 1
                heapq.heappush(heap, (f_nbr, h_nbr, counter, nbr, tentative_g, path + [nbr]))

    elapsed = (time.perf_counter() - t0) * 1000
    return SearchResult("A*", [], math.inf, expanded, elapsed, False, "No open route")


def greedy_best_first_search(graph: CityGraph, start: str, goal: str) -> SearchResult:
    """Greedy Best-First Search: expands the node with smallest heuristic h(n)."""
    _validate_nodes(graph, start, goal)
    t0 = time.perf_counter()

    if start == goal:
        return SearchResult(
            "Greedy Best-First", [start], 0.0, 0, (time.perf_counter() - t0) * 1000, True
        )

    counter = 0
    heap: List[Tuple[float, int, str, List[str]]] = [
        (graph.heuristic(start, goal), counter, start, [start])
    ]
    visited: Set[str] = {start}
    expanded = 0

    while heap:
        _h, _idx, node, path = heapq.heappop(heap)
        expanded += 1
        if node == goal:
            cost = graph.path_cost(path)
            elapsed = (time.perf_counter() - t0) * 1000
            return SearchResult(
                "Greedy Best-First",
                path,
                cost,
                expanded,
                elapsed,
                True,
                "Uses h(n) only; may not be optimal",
            )

        for nbr, _edge_time, _road_id in graph.neighbors(node):
            if nbr in visited:
                continue
            visited.add(nbr)
            counter += 1
            heapq.heappush(
                heap, (graph.heuristic(nbr, goal), counter, nbr, path + [nbr])
            )

    elapsed = (time.perf_counter() - t0) * 1000
    return SearchResult(
        "Greedy Best-First", [], math.inf, expanded, elapsed, False, "No open route"
    )


def hill_climbing_search(graph: CityGraph, start: str, goal: str) -> SearchResult:
    """Steepest-descent Hill Climbing: always step to the neighbor lowering h(n).

    Demonstrates why local search is incomplete: if every unvisited neighbor has
    h(nbr) >= h(current), the algorithm stops at a local minimum.
    """
    _validate_nodes(graph, start, goal)
    t0 = time.perf_counter()

    if start == goal:
        return SearchResult(
            "Hill Climbing", [start], 0.0, 0, (time.perf_counter() - t0) * 1000, True
        )

    current = start
    path = [start]
    visited = {start}
    expanded = 0

    while True:
        current_h = graph.heuristic(current, goal)
        expanded += 1
        candidates = [
            (graph.heuristic(nbr, goal), nbr)
            for nbr, _cost, _road_id in graph.neighbors(current)
            if nbr not in visited
        ]
        if not candidates:
            elapsed = (time.perf_counter() - t0) * 1000
            return SearchResult(
                "Hill Climbing",
                [],
                math.inf,
                expanded,
                elapsed,
                False,
                f"Dead end at {current}",
            )

        candidates.sort(key=lambda item: (item[0], item[1]))
        best_h, best_nbr = candidates[0]
        if best_h >= current_h:
            elapsed = (time.perf_counter() - t0) * 1000
            return SearchResult(
                "Hill Climbing",
                [],
                math.inf,
                expanded,
                elapsed,
                False,
                f"Stuck in local minimum at {current}",
            )

        current = best_nbr
        visited.add(current)
        path.append(current)

        if current == goal:
            cost = graph.path_cost(path)
            elapsed = (time.perf_counter() - t0) * 1000
            return SearchResult(
                "Hill Climbing",
                path,
                cost,
                expanded,
                elapsed,
                True,
                "Greedy local steps; not guaranteed optimal",
            )


def beam_search(
    graph: CityGraph, start: str, goal: str, beam_width: int = 3
) -> SearchResult:
    """Beam Search: keeps only the best `beam_width` paths by h(n) at each level."""
    _validate_nodes(graph, start, goal)
    if beam_width < 1:
        raise ValueError("beam_width must be at least 1.")
    t0 = time.perf_counter()

    label = f"Beam (k={beam_width})"
    if start == goal:
        return SearchResult(label, [start], 0.0, 0, (time.perf_counter() - t0) * 1000, True)

    frontier: List[List[str]] = [[start]]
    visited: Set[str] = {start}
    expanded = 0

    while frontier:
        next_candidates: List[Tuple[float, str, List[str]]] = []
        for path in frontier:
            node = path[-1]
            expanded += 1
            for nbr, _edge_time, _road_id in graph.neighbors(node):
                if nbr in path:
                    continue
                new_path = path + [nbr]
                if nbr == goal:
                    cost = graph.path_cost(new_path)
                    elapsed = (time.perf_counter() - t0) * 1000
                    return SearchResult(
                        label,
                        new_path,
                        cost,
                        expanded,
                        elapsed,
                        True,
                        f"Kept top {beam_width} paths per level",
                    )
                if nbr not in visited:
                    visited.add(nbr)
                    next_candidates.append((graph.heuristic(nbr, goal), nbr, new_path))

        next_candidates.sort(key=lambda item: (item[0], item[1]))
        frontier = [item[2] for item in next_candidates[:beam_width]]

    elapsed = (time.perf_counter() - t0) * 1000
    return SearchResult(
        label,
        [],
        math.inf,
        expanded,
        elapsed,
        False,
        f"Pruned out or no open route (k={beam_width})",
    )
