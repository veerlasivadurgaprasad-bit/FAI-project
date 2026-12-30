"""Shared result model for all search algorithms.

Syllabus module: Module II (Uninformed Search) & Module III (Informed Search).
Every search function returns a SearchResult so algorithms can be swapped and
compared through one uniform interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class SearchResult:
    """Standard output returned by every search algorithm."""

    algorithm: str
    path: List[str]
    cost: float
    nodes_expanded: int
    runtime_ms: float
    found: bool
    notes: str = ""
