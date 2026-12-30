"""Uninformed search algorithms written from scratch in plain Python.

Syllabus module: Module II — Uninformed Search Strategies.
Includes:
- Breadth-First Search (BFS) — fewest hops
- Uniform Cost Search (UCS) — optimal lowest travel time
- Depth-Limited Search (DLS) — bounded depth DFS
- Iterative Deepening Search (IDS) — increasing depth limits
"""

from __future__ import annotations

import heapq
import math
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

from search.graph import CityGraph
from search.models import SearchResult


def _validate_nodes(graph: CityGraph, start: str, goal: str) -> None:
    if start not in graph.graph:
        raise ValueError(f"Unknown start junction: {start}")
    if goal not in graph.graph:
        raise ValueError(f"Unknown goal junction: {goal}")


def breadth_first_search(graph: CityGraph, start: str, goal: str) -> SearchResult:
    """BFS: explores layer by layer, minimizing the number of road hops."""
    _validate_nodes(graph, start, goal)
    t0 = time.perf_counter()

    if start == goal:
        return SearchResult("BFS", [start], 0.0, 0, (time.perf_counter() - t0) * 1000, True)

    queue: deque[List[str]] = deque([[start]])
    visited = {start}
    expanded = 0

    while queue:
        path = queue.popleft()
        node = path[-1]
        expanded += 1

        for nbr, _cost, _road_id in graph.neighbors(node):
            if nbr in visited:
                continue
            new_path = path + [nbr]
            if nbr == goal:
                cost = graph.path_cost(new_path)
                elapsed = (time.perf_counter() - t0) * 1000
                return SearchResult(
                    "BFS", new_path, cost, expanded, elapsed, True, "Fewest road hops"
                )
            visited.add(nbr)
            queue.append(new_path)

    elapsed = (time.perf_counter() - t0) * 1000
    return SearchResult("BFS", [], math.inf, expanded, elapsed, False, "No open route")


def uniform_cost_search(graph: CityGraph, start: str, goal: str) -> SearchResult:
    """UCS (Dijkstra): expands the lowest cumulative travel-time node first."""
    _validate_nodes(graph, start, goal)
    t0 = time.perf_counter()

    if start == goal:
        return SearchResult("UCS", [start], 0.0, 0, (time.perf_counter() - t0) * 1000, True)

    # Priority queue items: (g_cost, tie_breaker, node, path)
    counter = 0
    heap: List[Tuple[float, int, str, List[str]]] = [(0.0, counter, start, [start])]
    best_cost: Dict[str, float] = {start: 0.0}
    expanded = 0

    while heap:
        g_cost, _idx, node, path = heapq.heappop(heap)
        if g_cost > best_cost.get(node, math.inf) + 1e-12:
            continue

        expanded += 1
        if node == goal:
            elapsed = (time.perf_counter() - t0) * 1000
            return SearchResult(
                "UCS", path, g_cost, expanded, elapsed, True, "Optimal travel time"
            )

        for nbr, edge_time, _road_id in graph.neighbors(node):
            new_cost = g_cost + edge_time
            if new_cost + 1e-12 < best_cost.get(nbr, math.inf):
                best_cost[nbr] = new_cost
                counter += 1
                heapq.heappush(heap, (new_cost, counter, nbr, path + [nbr]))

    elapsed = (time.perf_counter() - t0) * 1000
    return SearchResult("UCS", [], math.inf, expanded, elapsed, False, "No open route")


def _dls_helper(
    graph: CityGraph,
    node: str,
    goal: str,
    limit: int,
    path: List[str],
    stats: Dict[str, int],
) -> Tuple[Optional[List[str]], bool]:
    """Recursive helper returning (found_path_or_None, was_cutoff)."""
    if node == goal:
        return path, False
    if limit == 0:
        return None, True

    stats["expanded"] += 1
    cutoff_occurred = False
    for nbr, _cost, _road_id in graph.neighbors(node):
        if nbr in path:  # Prevent cycles on the current path
            continue
        result, child_cutoff = _dls_helper(graph, nbr, goal, limit - 1, path + [nbr], stats)
        if result is not None:
            return result, False
        if child_cutoff:
            cutoff_occurred = True

    return None, cutoff_occurred


def depth_limited_search(
    graph: CityGraph, start: str, goal: str, limit: int = 8
) -> SearchResult:
    """DLS: depth-first search stopped at a fixed hop limit."""
    _validate_nodes(graph, start, goal)
    if limit < 0:
        raise ValueError("Depth limit must be non-negative.")
    t0 = time.perf_counter()

    if start == goal:
        return SearchResult(
            f"DLS (limit={limit})", [start], 0.0, 0, (time.perf_counter() - t0) * 1000, True
        )

    stats = {"expanded": 0}
    found_path, cutoff = _dls_helper(graph, start, goal, limit, [start], stats)
    elapsed = (time.perf_counter() - t0) * 1000

    if found_path is not None:
        cost = graph.path_cost(found_path)
        return SearchResult(
            f"DLS (limit={limit})",
            found_path,
            cost,
            stats["expanded"],
            elapsed,
            True,
            f"Found within depth {limit}",
        )

    note = f"Depth limit {limit} reached" if cutoff else "No open route"
    return SearchResult(
        f"DLS (limit={limit})", [], math.inf, stats["expanded"], elapsed, False, note
    )


def iterative_deepening_search(
    graph: CityGraph, start: str, goal: str, max_depth: int = 12
) -> SearchResult:
    """IDS: repeats DLS for depth = 0, 1, ..., max_depth until the goal is found."""
    _validate_nodes(graph, start, goal)
    if max_depth < 0:
        raise ValueError("max_depth must be non-negative.")
    t0 = time.perf_counter()

    if start == goal:
        return SearchResult("IDS", [start], 0.0, 0, (time.perf_counter() - t0) * 1000, True)

    total_expanded = 0
    for depth in range(max_depth + 1):
        stats = {"expanded": 0}
        found_path, cutoff = _dls_helper(graph, start, goal, depth, [start], stats)
        total_expanded += stats["expanded"]
        if found_path is not None:
            cost = graph.path_cost(found_path)
            elapsed = (time.perf_counter() - t0) * 1000
            return SearchResult(
                "IDS",
                found_path,
                cost,
                total_expanded,
                elapsed,
                True,
                f"Found at depth {depth} (fewest hops)",
            )
        if not cutoff:
            break  # Entire reachable graph explored without finding goal

    elapsed = (time.perf_counter() - t0) * 1000
    note = f"Not found within max depth {max_depth}" if total_expanded > 0 else "No open route"
    return SearchResult("IDS", [], math.inf, total_expanded, elapsed, False, note)
