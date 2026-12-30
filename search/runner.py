"""Uniform registry and comparison helper for all search algorithms.

Syllabus module: Module II & Module III.
Provides one common interface: run_search(name, graph, start, goal) -> SearchResult.
"""

from __future__ import annotations

from typing import Callable, Dict, List

from search.graph import CityGraph
from search.informed import (
    a_star_search,
    beam_search,
    greedy_best_first_search,
    hill_climbing_search,
)
from search.models import SearchResult
from search.uninformed import (
    breadth_first_search,
    depth_limited_search,
    iterative_deepening_search,
    uniform_cost_search,
)

SearchFn = Callable[[CityGraph, str, str], SearchResult]

ALGORITHMS: Dict[str, SearchFn] = {
    "BFS": breadth_first_search,
    "UCS": uniform_cost_search,
    "DLS": lambda g, s, t: depth_limited_search(g, s, t, limit=8),
    "IDS": lambda g, s, t: iterative_deepening_search(g, s, t, max_depth=12),
    "Greedy Best-First": greedy_best_first_search,
    "A*": a_star_search,
    "Hill Climbing": hill_climbing_search,
    "Beam": lambda g, s, t: beam_search(g, s, t, beam_width=3),
}


def run_search(name: str, graph: CityGraph, start: str, goal: str) -> SearchResult:
    """Run a registered search algorithm by name."""
    if name not in ALGORITHMS:
        raise KeyError(f"Unknown algorithm '{name}'. Options: {list(ALGORITHMS)}")
    return ALGORITHMS[name](graph, start, goal)


def compare_algorithms(graph: CityGraph, start: str, goal: str) -> List[SearchResult]:
    """Run every registered search algorithm on the same (start, goal) query."""
    return [fn(graph, start, goal) for fn in ALGORITHMS.values()]
