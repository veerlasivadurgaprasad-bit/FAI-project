"""Phase 2 tests: search algorithms, optimality, blocking, traffic, and interface."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from search import (
    ALGORITHMS,
    a_star_search,
    compare_algorithms,
    load_city_graph,
    run_search,
    uniform_cost_search,
)


def test_astar_matches_ucs_on_100_random_pairs() -> None:
    """Acceptance test 1: A* and UCS return the same route cost on 100 random pairs."""
    graph = load_city_graph()
    nodes = graph.node_ids()
    rng = random.Random(42)

    for _ in range(100):
        start, goal = rng.sample(nodes, 2)
        astar_res = a_star_search(graph, start, goal)
        ucs_res = uniform_cost_search(graph, start, goal)

        assert astar_res.found and ucs_res.found
        assert math.isclose(astar_res.cost, ucs_res.cost, rel_tol=1e-9, abs_tol=1e-9), (
            f"Cost mismatch on {start}->{goal}: A*={astar_res.cost}, UCS={ucs_res.cost}"
        )
        assert math.isclose(graph.path_cost(astar_res.path), astar_res.cost, abs_tol=1e-9)
        assert astar_res.path[0] == start and astar_res.path[-1] == goal


def test_heuristic_is_admissible() -> None:
    """Verify h(u, goal) never exceeds the true optimal UCS travel time."""
    graph = load_city_graph()
    nodes = graph.node_ids()
    rng = random.Random(7)

    for _ in range(100):
        start, goal = rng.sample(nodes, 2)
        true_cost = uniform_cost_search(graph, start, goal).cost
        h_val = graph.heuristic(start, goal)
        assert h_val <= true_cost + 1e-9, (
            f"Heuristic overestimates on {start}->{goal}: h={h_val} > cost={true_cost}"
        )


def test_blocked_road_never_appears_in_route() -> None:
    """Acceptance test 2: a blocked road never appears in any algorithm's route."""
    graph = load_city_graph()
    base = a_star_search(graph, "J01", "J30")
    assert base.found and len(base.path) >= 2

    # Block the first road along the default A* route
    first_road = graph.get_road(base.path[0], base.path[1])
    assert first_road is not None
    graph.set_road_blocked(first_road["id"], True)

    for name in ALGORITHMS:
        res = run_search(name, graph, "J01", "J30")
        if res.found:
            assert not graph.path_uses_blocked_road(res.path), (
                f"{name} used a blocked road in {res.path}"
            )
            assert math.isclose(graph.path_cost(res.path), res.cost, abs_tol=1e-9)

    # Confirm A* actually found an alternate open route
    rerouted = a_star_search(graph, "J01", "J30")
    assert rerouted.found
    assert rerouted.path != base.path


def test_no_open_route_handled_gracefully() -> None:
    """Blocking all roads leaving J01 must return found=False without crashing."""
    graph = load_city_graph()
    for _nbr, _cost, road_id in graph.neighbors("J01"):
        graph.set_road_blocked(road_id, True)

    for res in compare_algorithms(graph, "J01", "J15"):
        assert not res.found
        assert res.path == []
        assert math.isinf(res.cost)


def test_traffic_changes_route_cost_and_choice() -> None:
    """Heavy traffic on the best path increases cost and can shift the route."""
    graph = load_city_graph()
    base = a_star_search(graph, "J01", "J18")
    assert base.found

    # Make the middle road on the optimal path heavily congested
    mid_road = graph.get_road(base.path[1], base.path[2])
    assert mid_road is not None
    graph.set_road_traffic(mid_road["id"], 6.0)

    updated = a_star_search(graph, "J01", "J18")
    assert updated.found
    assert updated.cost >= base.cost
    assert updated.path != base.path


def test_same_start_and_goal_all_algorithms() -> None:
    graph = load_city_graph()
    for res in compare_algorithms(graph, "J10", "J10"):
        assert res.found
        assert res.path == ["J10"]
        assert res.cost == 0.0
        assert res.nodes_expanded == 0


def test_common_interface_and_no_networkx_pathfinding() -> None:
    graph = load_city_graph()
    results = compare_algorithms(graph, "J03", "J28")
    assert len(results) == len(ALGORITHMS) == 8
    for res in results:
        assert isinstance(res.algorithm, str)
        assert isinstance(res.path, list)
        assert isinstance(res.cost, float)
        assert isinstance(res.nodes_expanded, int)
        assert isinstance(res.runtime_ms, float)
        assert isinstance(res.found, bool)

    # Confirm search code never delegates path-finding to NetworkX
    forbidden = ["shortest_path", "astar_path", "dijkstra_path", "all_simple_paths"]
    for py_file in (ROOT / "search").glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Forbidden NetworkX call '{token}' found in {py_file.name}"
