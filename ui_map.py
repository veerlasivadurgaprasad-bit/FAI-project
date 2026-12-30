"""Plotly interactive city map builder for the Streamlit interface."""

from __future__ import annotations

from typing import List, Optional, Tuple

import plotly.graph_objects as go

from assignment.models import Ambulance, Hospital
from search.graph import CityGraph


def _edge_coords(
    graph: CityGraph, path: List[str]
) -> Tuple[List[Optional[float]], List[Optional[float]]]:
    xs: List[Optional[float]] = []
    ys: List[Optional[float]] = []
    for u, v in zip(path, path[1:]):
        a = graph.get_junction(u)
        b = graph.get_junction(v)
        xs.extend([a["x"], b["x"], None])
        ys.extend([a["y"], b["y"], None])
    return xs, ys


def build_city_map(
    graph: CityGraph,
    ambulances: Optional[List[Ambulance]] = None,
    hospitals: Optional[List[Hospital]] = None,
    patient_location: Optional[str] = None,
    leg1_path: Optional[List[str]] = None,
    leg2_path: Optional[List[str]] = None,
    comparison_path: Optional[List[str]] = None,
    comparison_label: str = "Selected route",
    title: str = "Simulated City Road Network (10 km × 10 km)",
) -> go.Figure:
    """Create an interactive Plotly figure showing roads, units, hospitals, and routes."""
    fig = go.Figure()

    # 1. Draw roads grouped by visual status: open normal, heavy traffic, blocked
    normal_x, normal_y, normal_text = [], [], []
    traffic_x, traffic_y, traffic_text = [], [], []
    blocked_x, blocked_y, blocked_text = [], [], []

    mid_x, mid_y, mid_hover = [], [], []

    for r in graph.list_roads():
        a = graph.get_junction(r["from"])
        b = graph.get_junction(r["to"])
        label = (
            f"{r['id']} {r['name']}<br>"
            f"{r['from']} ↔ {r['to']}<br>"
            f"Distance: {r['distance_km']:.2f} km | Speed: {r['speed_kmh']:.0f} km/h<br>"
            f"Traffic: {r['traffic_factor']:.1f}× | Blocked: {r['blocked']}"
        )
        mid_x.append((a["x"] + b["x"]) / 2)
        mid_y.append((a["y"] + b["y"]) / 2)
        mid_hover.append(label)

        if r["blocked"]:
            blocked_x.extend([a["x"], b["x"], None])
            blocked_y.extend([a["y"], b["y"], None])
            blocked_text.append(r["id"])
        elif r["traffic_factor"] > 1.2:
            traffic_x.extend([a["x"], b["x"], None])
            traffic_y.extend([a["y"], b["y"], None])
            traffic_text.append(r["id"])
        else:
            normal_x.extend([a["x"], b["x"], None])
            normal_y.extend([a["y"], b["y"], None])
            normal_text.append(r["id"])

    if normal_x:
        fig.add_trace(
            go.Scatter(
                x=normal_x,
                y=normal_y,
                mode="lines",
                line=dict(color="rgba(148, 163, 184, 0.45)", width=2.4),
                name="Open road",
                hoverinfo="skip",
            )
        )
    if traffic_x:
        fig.add_trace(
            go.Scatter(
                x=traffic_x,
                y=traffic_y,
                mode="lines",
                line=dict(color="#FBBF24", width=3.6),
                name="Heavy traffic",
                hoverinfo="skip",
            )
        )
    if blocked_x:
        fig.add_trace(
            go.Scatter(
                x=blocked_x,
                y=blocked_y,
                mode="lines",
                line=dict(color="#F87171", width=3.6, dash="dash"),
                name="Blocked road",
                hoverinfo="skip",
            )
        )

    # Invisible midpoint markers for informative road hover tooltips
    fig.add_trace(
        go.Scatter(
            x=mid_x,
            y=mid_y,
            mode="markers",
            marker=dict(size=8, color="rgba(0,0,0,0)"),
            hovertext=mid_hover,
            hoverinfo="text",
            showlegend=False,
        )
    )

    # 2. Optional highlighted routes
    if comparison_path and len(comparison_path) >= 2:
        cx, cy = _edge_coords(graph, comparison_path)
        fig.add_trace(
            go.Scatter(
                x=cx,
                y=cy,
                mode="lines",
                line=dict(color="#38BDF8", width=5.5),
                name=comparison_label,
                hoverinfo="skip",
            )
        )

    if leg1_path and len(leg1_path) >= 2:
        l1x, l1y = _edge_coords(graph, leg1_path)
        fig.add_trace(
            go.Scatter(
                x=l1x,
                y=l1y,
                mode="lines",
                line=dict(color="#38BDF8", width=6),
                name="Leg 1: Ambulance → Patient",
                hoverinfo="skip",
            )
        )

    if leg2_path and len(leg2_path) >= 2:
        l2x, l2y = _edge_coords(graph, leg2_path)
        fig.add_trace(
            go.Scatter(
                x=l2x,
                y=l2y,
                mode="lines",
                line=dict(color="#FB7185", width=6),
                name="Leg 2: Patient → Hospital",
                hoverinfo="skip",
            )
        )

    # 3. Junction nodes
    j_x, j_y, j_lbl, j_hover = [], [], [], []
    for jid in graph.node_ids():
        j = graph.get_junction(jid)
        j_x.append(j["x"])
        j_y.append(j["y"])
        j_lbl.append(jid)
        j_hover.append(f"<b>{jid}</b> — {j['name']}<br>District: {j['district']}")

    fig.add_trace(
        go.Scatter(
            x=j_x,
            y=j_y,
            mode="markers+text",
            marker=dict(
                size=10,
                color="#E2E8F0",
                line=dict(color="rgba(15, 23, 42, 0.85)", width=1.4),
            ),
            text=j_lbl,
            textposition="bottom center",
            textfont=dict(size=9.5, color="#CBD5E1"),
            hovertext=j_hover,
            hoverinfo="text",
            name="Junctions",
        )
    )

    # 4. Hospitals
    if hospitals:
        h_x, h_y, h_hover, h_color = [], [], [], []
        for h in hospitals:
            j = graph.get_junction(h.location)
            h_x.append(j["x"] + 0.16)
            h_y.append(j["y"] + 0.16)
            specs = ", ".join(h.specialities)
            h_hover.append(
                f"<b>{h.id} — {h.name}</b><br>"
                f"Junction: {h.location}<br>"
                f"Free beds: {h.free_beds}/{h.total_beds}<br>"
                f"Specialities: {specs}"
            )
            h_color.append("#2DD4BF" if h.free_beds > 0 else "#FB923C")

        fig.add_trace(
            go.Scatter(
                x=h_x,
                y=h_y,
                mode="markers",
                marker=dict(
                    symbol="cross",
                    size=16,
                    color=h_color,
                    line=dict(color="#0F172A", width=1.2),
                ),
                hovertext=h_hover,
                hoverinfo="text",
                name="Hospitals (teal=beds, orange=full)",
            )
        )

    # 5. Ambulances
    if ambulances:
        a_x, a_y, a_hover, a_color = [], [], [], []
        for a in ambulances:
            j = graph.get_junction(a.location)
            a_x.append(j["x"] - 0.16)
            a_y.append(j["y"] + 0.16)
            a_hover.append(
                f"<b>{a.id} — {a.name}</b><br>"
                f"Type: {a.type} | Status: {a.status}<br>"
                f"Junction: {a.location}"
            )
            a_color.append("#4ADE80" if a.status == "free" else "#64748B")

        fig.add_trace(
            go.Scatter(
                x=a_x,
                y=a_y,
                mode="markers",
                marker=dict(
                    symbol="triangle-up",
                    size=15,
                    color=a_color,
                    line=dict(color="#0F172A", width=1.2),
                ),
                hovertext=a_hover,
                hoverinfo="text",
                name="Ambulances (green=free, gray=busy)",
            )
        )

    # 6. Patient marker
    if patient_location:
        pj = graph.get_junction(patient_location)
        fig.add_trace(
            go.Scatter(
                x=[pj["x"]],
                y=[pj["y"]],
                mode="markers",
                marker=dict(
                    symbol="star",
                    size=21,
                    color="#F43F5E",
                    line=dict(color="#FFFFFF", width=1.4),
                ),
                hovertext=[f"<b>Patient location</b>: {patient_location} ({pj['name']})"],
                hoverinfo="text",
                name="Patient",
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(color="#F8FAFC", size=16)),
        xaxis=dict(
            title=dict(text="East–West (km)", font=dict(color="#94A3B8")),
            tickfont=dict(color="#CBD5E1"),
            range=[0, 10.2],
            zeroline=False,
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.14)",
        ),
        yaxis=dict(
            title=dict(text="North–South (km)", font=dict(color="#94A3B8")),
            tickfont=dict(color="#CBD5E1"),
            range=[0, 9.6],
            zeroline=False,
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.14)",
            scaleanchor="x",
        ),
        height=560,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.22,
            xanchor="left",
            x=0,
            font=dict(color="#E2E8F0"),
            bgcolor="rgba(0,0,0,0)",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.28)",
    )
    return fig
