"""City road graph stored in NetworkX with plain-Python traversal helpers.

Syllabus module: Module II (State-space graph) & Module III (Admissible heuristic).
IMPORTANT: NetworkX is used strictly to STORE nodes and edges. No NetworkX
path-finding functions are called anywhere in this project.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx

DEFAULT_CITY_PATH = Path(__file__).resolve().parent.parent / "data" / "city.json"


def compute_travel_time_minutes(
    distance_km: float, speed_kmh: float, traffic_factor: float = 1.0
) -> float:
    """Compute edge travel time in minutes: (distance / speed) * 60 * traffic."""
    if speed_kmh <= 0:
        raise ValueError("Road speed must be positive.")
    if traffic_factor < 1.0:
        raise ValueError("Traffic factor must be at least 1.0.")
    return (distance_km / speed_kmh) * 60.0 * traffic_factor


class CityGraph:
    """Road network wrapper exposing neighbors, costs, traffic, and heuristics."""

    def __init__(self, city_data: Dict[str, Any]) -> None:
        self.meta: Dict[str, Any] = dict(city_data.get("meta", {}))
        self.max_speed_kmh: float = float(self.meta.get("max_speed_kmh", 60.0))
        self.graph: nx.Graph = nx.Graph()

        for junction in city_data["junctions"]:
            jid = str(junction["id"])
            self.graph.add_node(
                jid,
                name=str(junction["name"]),
                district=str(junction.get("district", "")),
                x=float(junction["x"]),
                y=float(junction["y"]),
            )

        for road in city_data["roads"]:
            u = str(road["from"])
            v = str(road["to"])
            self.graph.add_edge(
                u,
                v,
                id=str(road["id"]),
                name=str(road["name"]),
                distance_km=float(road["distance_km"]),
                speed_kmh=float(road["speed_kmh"]),
                traffic_factor=float(road.get("traffic_factor", 1.0)),
                blocked=bool(road.get("blocked", False)),
                road_class=str(road.get("road_class", "main")),
            )

        # Keep max_speed accurate in case custom city data is supplied.
        speeds = [float(data["speed_kmh"]) for _, _, data in self.graph.edges(data=True)]
        if speeds:
            self.max_speed_kmh = max(speeds)

    def node_ids(self) -> List[str]:
        """Return sorted junction IDs."""
        return sorted(self.graph.nodes())

    def get_junction(self, node_id: str) -> Dict[str, Any]:
        """Return attributes for a junction."""
        data = dict(self.graph.nodes[node_id])
        data["id"] = node_id
        return data

    def get_road(self, u: str, v: str) -> Optional[Dict[str, Any]]:
        """Return road edge data between u and v, or None if not connected."""
        if not self.graph.has_edge(u, v):
            return None
        data = dict(self.graph.edges[u, v])
        data["from"] = u
        data["to"] = v
        return data

    def get_road_by_id(self, road_id: str) -> Optional[Tuple[str, str, Dict[str, Any]]]:
        """Locate a road edge by its road ID."""
        for u, v, data in self.graph.edges(data=True):
            if data["id"] == road_id:
                return u, v, data
        return None

    def list_roads(self) -> List[Dict[str, Any]]:
        """Return all roads sorted by road ID."""
        roads: List[Dict[str, Any]] = []
        for u, v, data in self.graph.edges(data=True):
            entry = dict(data)
            entry["from"] = u
            entry["to"] = v
            roads.append(entry)
        roads.sort(key=lambda r: r["id"])
        return roads

    def edge_cost(self, u: str, v: str) -> float:
        """Return travel time in minutes for an open road, or infinity if blocked."""
        if not self.graph.has_edge(u, v):
            return math.inf
        data = self.graph.edges[u, v]
        if data.get("blocked", False):
            return math.inf
        return compute_travel_time_minutes(
            float(data["distance_km"]),
            float(data["speed_kmh"]),
            float(data.get("traffic_factor", 1.0)),
        )

    def neighbors(self, node_id: str) -> List[Tuple[str, float, str]]:
        """Return open adjacent roads as (neighbor_id, cost_minutes, road_id).

        Blocked roads are omitted completely so search algorithms can never use them.
        Sorted by neighbor_id for deterministic tie-breaking.
        """
        result: List[Tuple[str, float, str]] = []
        for nbr in self.graph.neighbors(node_id):
            data = self.graph.edges[node_id, nbr]
            if data.get("blocked", False):
                continue
            cost = compute_travel_time_minutes(
                float(data["distance_km"]),
                float(data["speed_kmh"]),
                float(data.get("traffic_factor", 1.0)),
            )
            result.append((nbr, cost, str(data["id"])))
        result.sort(key=lambda item: item[0])
        return result

    def heuristic(self, node_id: str, goal_id: str) -> float:
        """Admissible straight-line travel time estimate in minutes.

        h(n) = (straight_line_distance_km / max_speed_kmh) * 60.0
        Never overestimates because every road is >= straight-line distance,
        speed <= max_speed_kmh, and traffic_factor >= 1.0.
        """
        a = self.graph.nodes[node_id]
        b = self.graph.nodes[goal_id]
        dist_km = math.hypot(float(b["x"]) - float(a["x"]), float(b["y"]) - float(a["y"]))
        return (dist_km / self.max_speed_kmh) * 60.0

    def path_cost(self, path: List[str]) -> float:
        """Sum travel time along a sequence of junction IDs."""
        if not path:
            return math.inf
        total = 0.0
        for u, v in zip(path, path[1:]):
            c = self.edge_cost(u, v)
            if math.isinf(c):
                return math.inf
            total += c
        return total

    def path_uses_blocked_road(self, path: List[str]) -> bool:
        """Return True if any consecutive pair in path is missing or blocked."""
        for u, v in zip(path, path[1:]):
            if not self.graph.has_edge(u, v):
                return True
            if self.graph.edges[u, v].get("blocked", False):
                return True
        return False

    def set_road_blocked(self, road_id: str, blocked: bool) -> None:
        """Block or unblock a road by its ID."""
        found = self.get_road_by_id(road_id)
        if found is None:
            raise KeyError(f"Unknown road ID: {road_id}")
        _, _, data = found
        data["blocked"] = bool(blocked)

    def set_road_traffic(self, road_id: str, traffic_factor: float) -> None:
        """Set the traffic multiplier (>= 1.0) on a single road."""
        if traffic_factor < 1.0:
            raise ValueError("Traffic factor must be >= 1.0.")
        found = self.get_road_by_id(road_id)
        if found is None:
            raise KeyError(f"Unknown road ID: {road_id}")
        _, _, data = found
        data["traffic_factor"] = float(traffic_factor)

    def set_all_traffic(self, traffic_factor: float) -> None:
        """Set the same traffic multiplier (>= 1.0) on every road."""
        if traffic_factor < 1.0:
            raise ValueError("Traffic factor must be >= 1.0.")
        for _, _, data in self.graph.edges(data=True):
            data["traffic_factor"] = float(traffic_factor)

    def blocked_road_ids(self) -> Set[str]:
        """Return the set of currently blocked road IDs."""
        return {
            str(data["id"])
            for _, _, data in self.graph.edges(data=True)
            if data.get("blocked", False)
        }

    def reset_roads(self) -> None:
        """Clear all road blocks and reset traffic multipliers to 1.0."""
        for _, _, data in self.graph.edges(data=True):
            data["blocked"] = False
            data["traffic_factor"] = 1.0

    def copy(self) -> "CityGraph":
        """Return an independent deep copy of this CityGraph."""
        clone = object.__new__(CityGraph)
        clone.meta = dict(self.meta)
        clone.max_speed_kmh = self.max_speed_kmh
        clone.graph = self.graph.copy()
        return clone


def load_city_graph(path: Optional[Path] = None) -> CityGraph:
    """Load the simulated city JSON file into a CityGraph instance."""
    city_path = path or DEFAULT_CITY_PATH
    data = json.loads(city_path.read_text(encoding="utf-8"))
    return CityGraph(data)
