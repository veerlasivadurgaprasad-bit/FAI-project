"""Streamlit web interface for the AI Ambulance Dispatcher (simulated city).

Run with:
    streamlit run app.py

Every screen displays: "Simulation for learning. Not for real emergencies."
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import DispatcherAgent, DispatchOutcome, PatientCase
from knowledge import (
    AGE_GROUPS,
    RULES,
    SYMPTOM_IDS,
    get_symptom_category,
    get_symptom_display_name,
)
from llm import is_llm_configured, parse_free_text_symptoms
from search import ALGORITHMS, compare_algorithms, run_search
from ui_map import build_city_map

DISCLAIMER = "Simulation for learning. Not for real emergencies."

URGENCY_COLORS: Dict[str, str] = {
    "Critical": "#FB7185",
    "High": "#FB923C",
    "Medium": "#FACC15",
    "Low": "#4ADE80",
}

st.set_page_config(page_title="AI Ambulance Dispatcher", page_icon="🚑", layout="wide")


def apply_glassmorphism_theme() -> None:
    """Inject offline-safe glassmorphism CSS for frosted translucent cards."""
    st.markdown(
        """
        <style>
        /* Ambient deep gradient mesh so frosted glass blur stands out */
        .stApp {
            background:
                radial-gradient(circle at 12% 18%, rgba(56, 189, 248, 0.24), transparent 36%),
                radial-gradient(circle at 86% 12%, rgba(244, 63, 94, 0.22), transparent 34%),
                radial-gradient(circle at 74% 85%, rgba(45, 212, 191, 0.18), transparent 38%),
                radial-gradient(circle at 20% 82%, rgba(99, 102, 241, 0.22), transparent 40%),
                linear-gradient(135deg, #09111f 0%, #101b30 48%, #0b1628 100%);
            background-attachment: fixed;
            color: #F1F5F9;
        }

        /* Make header transparent over the ambient mesh */
        header[data-testid="stHeader"] {
            background: rgba(9, 17, 31, 0.45);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        }

        /* Sidebar frosted glass panel */
        section[data-testid="stSidebar"] {
            background: rgba(15, 23, 42, 0.48);
            backdrop-filter: blur(18px) saturate(145%);
            -webkit-backdrop-filter: blur(18px) saturate(145%);
            border-right: 1px solid rgba(255, 255, 255, 0.14);
        }

        /* Typography readability */
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp label, .stApp p, .stApp li, .stApp span {
            color: #F1F5F9;
        }
        .stApp [data-testid="stCaptionContainer"] p {
            color: #CBD5E1;
        }

        /* Glass hero header card */
        .glass-hero {
            background: rgba(255, 255, 255, 0.07);
            backdrop-filter: blur(16px) saturate(150%);
            -webkit-backdrop-filter: blur(16px) saturate(150%);
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 18px;
            padding: 18px 24px;
            margin-bottom: 14px;
            box-shadow: 0 10px 32px rgba(2, 6, 23, 0.42);
        }
        .glass-hero h1 {
            margin: 0 0 4px 0;
            font-size: 2rem;
            letter-spacing: -0.02em;
        }
        .glass-hero p {
            margin: 0;
            color: #CBD5E1;
            font-size: 0.96rem;
        }
        .glass-disclaimer {
            display: inline-block;
            background: rgba(251, 191, 36, 0.16);
            border: 1px solid rgba(251, 191, 36, 0.42);
            color: #FDE68A;
            border-radius: 999px;
            padding: 4px 12px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 10px;
        }

        /* Frosted glass metric cards */
        div[data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.08);
            backdrop-filter: blur(14px) saturate(140%);
            -webkit-backdrop-filter: blur(14px) saturate(140%);
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 14px;
            padding: 12px 14px;
            box-shadow: 0 6px 22px rgba(2, 6, 23, 0.30);
        }
        div[data-testid="stMetric"] label {
            color: #94A3B8 !important;
        }
        div[data-testid="stMetricValue"] {
            color: #F8FAFC !important;
        }

        /* Glass expanders */
        details[data-testid="stExpander"] {
            background: rgba(255, 255, 255, 0.06);
            backdrop-filter: blur(14px) saturate(135%);
            -webkit-backdrop-filter: blur(14px) saturate(135%);
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 14px;
            box-shadow: 0 8px 24px rgba(2, 6, 23, 0.28);
            margin-bottom: 10px;
            overflow: hidden;
        }
        details[data-testid="stExpander"] summary {
            background: rgba(255, 255, 255, 0.04);
        }

        /* Glass Plotly chart containers */
        div[data-testid="stPlotlyChart"] {
            background: rgba(255, 255, 255, 0.06);
            backdrop-filter: blur(16px) saturate(140%);
            -webkit-backdrop-filter: blur(16px) saturate(140%);
            border: 1px solid rgba(255, 255, 255, 0.15);
            border-radius: 16px;
            padding: 8px;
            box-shadow: 0 10px 30px rgba(2, 6, 23, 0.36);
        }

        /* Glass alerts */
        div[data-testid="stAlert"] {
            background: rgba(255, 255, 255, 0.08);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(255, 255, 255, 0.18);
            border-radius: 12px;
        }

        /* Glass dataframes */
        div[data-testid="stDataFrame"] {
            background: rgba(255, 255, 255, 0.06);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 14px;
            padding: 6px;
        }

        /* Translucent inputs */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="textarea"] > div,
        textarea, input {
            background: rgba(15, 23, 42, 0.50) !important;
            border-color: rgba(255, 255, 255, 0.18) !important;
            border-radius: 10px !important;
            color: #F8FAFC !important;
        }

        /* Glass tabs */
        div[data-baseweb="tab-list"] {
            background: rgba(255, 255, 255, 0.06);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 14px;
            padding: 6px;
            gap: 6px;
        }
        button[data-baseweb="tab"] {
            border-radius: 10px !important;
            padding: 6px 16px !important;
            color: #CBD5E1 !important;
            transition: all 0.18s ease;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            background: linear-gradient(135deg, rgba(56, 189, 248, 0.28), rgba(45, 212, 191, 0.20)) !important;
            border: 1px solid rgba(56, 189, 248, 0.48) !important;
            color: #F8FAFC !important;
        }

        /* Glass buttons */
        div.stButton > button {
            background: rgba(255, 255, 255, 0.09);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.20);
            border-radius: 12px;
            color: #F8FAFC;
            font-weight: 600;
            transition: transform 0.15s ease, box-shadow 0.15s ease, border-color 0.15s ease;
        }
        div.stButton > button:hover {
            transform: translateY(-1px);
            border-color: rgba(56, 189, 248, 0.65);
            box-shadow: 0 6px 18px rgba(56, 189, 248, 0.22);
        }
        div.stButton > button[kind="primary"] {
            background: linear-gradient(135deg, rgba(244, 63, 94, 0.85), rgba(225, 29, 72, 0.85));
            border: 1px solid rgba(253, 164, 175, 0.55);
            box-shadow: 0 8px 22px rgba(244, 63, 94, 0.30);
        }
        div.stButton > button[kind="primary"]:hover {
            box-shadow: 0 10px 26px rgba(244, 63, 94, 0.46);
            border-color: rgba(255, 228, 230, 0.85);
        }
        /* Urgency highlight card */
        .glass-urgency {
            padding: 12px 10px;
            border-radius: 14px;
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            text-align: center;
            box-shadow: 0 6px 22px rgba(2, 6, 23, 0.32);
        }
        /* Code block glass surface */
        pre, code {
            background: rgba(15, 23, 42, 0.55) !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            border-radius: 10px !important;
            color: #E2E8F0 !important;
        }

        /* ---------------- Landing Page & Footer ---------------- */
        .landing-hero {
            background:
                radial-gradient(circle at 85% 20%, rgba(244, 63, 94, 0.20), transparent 45%),
                radial-gradient(circle at 12% 80%, rgba(56, 189, 248, 0.22), transparent 48%),
                rgba(255, 255, 255, 0.07);
            backdrop-filter: blur(20px) saturate(155%);
            -webkit-backdrop-filter: blur(20px) saturate(155%);
            border: 1px solid rgba(255, 255, 255, 0.18);
            border-radius: 24px;
            padding: 46px 40px 40px 40px;
            margin: 6px 0 24px 0;
            text-align: center;
            box-shadow: 0 18px 48px rgba(2, 6, 23, 0.48);
        }
        .landing-title {
            font-size: 3rem;
            font-weight: 800;
            line-height: 1.12;
            letter-spacing: -0.03em;
            margin: 10px 0 14px 0;
            background: linear-gradient(90deg, #F8FAFC 0%, #7DD3FC 48%, #FDA4AF 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .landing-subtitle {
            max-width: 720px;
            margin: 0 auto 10px auto;
            color: #CBD5E1;
            font-size: 1.12rem;
            line-height: 1.6;
        }
        .landing-section-title {
            font-size: 1.45rem;
            font-weight: 700;
            margin: 28px 0 4px 0;
            color: #F8FAFC;
            letter-spacing: -0.01em;
        }
        .landing-section-sub {
            color: #94A3B8;
            font-size: 0.94rem;
            margin-bottom: 14px;
        }
        .glass-stat-card {
            background: rgba(255, 255, 255, 0.08);
            backdrop-filter: blur(16px) saturate(140%);
            -webkit-backdrop-filter: blur(16px) saturate(140%);
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 18px;
            padding: 18px 16px;
            text-align: center;
            box-shadow: 0 10px 28px rgba(2, 6, 23, 0.34);
            height: 100%;
        }
        .glass-stat-value {
            font-size: 1.85rem;
            font-weight: 800;
            color: #F8FAFC;
            line-height: 1.2;
        }
        .glass-stat-label {
            font-size: 0.85rem;
            color: #94A3B8;
            margin-top: 4px;
        }
        .glass-step-card {
            background: rgba(255, 255, 255, 0.065);
            backdrop-filter: blur(14px) saturate(140%);
            -webkit-backdrop-filter: blur(14px) saturate(140%);
            border: 1px solid rgba(255, 255, 255, 0.15);
            border-radius: 16px;
            padding: 18px 16px;
            min-height: 152px;
            box-shadow: 0 8px 24px rgba(2, 6, 23, 0.28);
        }
        .step-badge {
            display: inline-block;
            background: linear-gradient(135deg, rgba(56, 189, 248, 0.30), rgba(45, 212, 191, 0.22));
            border: 1px solid rgba(56, 189, 248, 0.45);
            color: #BAE6FD;
            font-size: 0.72rem;
            font-weight: 700;
            border-radius: 999px;
            padding: 2px 10px;
            margin-bottom: 8px;
        }
        .step-title {
            font-size: 1rem;
            font-weight: 700;
            color: #F8FAFC;
            margin-bottom: 6px;
        }
        .step-desc {
            font-size: 0.84rem;
            color: #CBD5E1;
            line-height: 1.48;
        }
        .glass-module-card {
            background: rgba(255, 255, 255, 0.06);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.13);
            border-radius: 14px;
            padding: 14px 14px;
            min-height: 112px;
            margin-bottom: 12px;
        }
        .mod-tag {
            font-size: 0.72rem;
            font-weight: 700;
            color: #7DD3FC;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .mod-title {
            font-size: 0.96rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 3px 0 4px 0;
        }
        .mod-desc {
            font-size: 0.81rem;
            color: #CBD5E1;
            line-height: 1.42;
        }
        .glass-cta-banner {
            background:
                linear-gradient(135deg, rgba(56, 189, 248, 0.16), rgba(244, 63, 94, 0.14));
            backdrop-filter: blur(18px) saturate(150%);
            -webkit-backdrop-filter: blur(18px) saturate(150%);
            border: 1px solid rgba(255, 255, 255, 0.20);
            border-radius: 20px;
            padding: 26px 28px;
            margin: 26px 0 18px 0;
            text-align: center;
            box-shadow: 0 12px 34px rgba(2, 6, 23, 0.36);
        }
        .glass-footer {
            background: rgba(15, 23, 42, 0.45);
            backdrop-filter: blur(18px) saturate(140%);
            -webkit-backdrop-filter: blur(18px) saturate(140%);
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 20px;
            padding: 26px 28px 18px 28px;
            margin-top: 34px;
            box-shadow: 0 10px 30px rgba(2, 6, 23, 0.35);
        }
        .footer-grid {
            display: grid;
            grid-template-columns: 1.5fr 1fr 1fr;
            gap: 24px;
            padding-bottom: 16px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.10);
        }
        @media (max-width: 768px) {
            .footer-grid {
                grid-template-columns: 1fr;
            }
            .landing-title {
                font-size: 2.15rem;
            }
        }
        .footer-heading {
            font-size: 0.92rem;
            font-weight: 700;
            color: #F8FAFC;
            margin-bottom: 8px;
        }
        .footer-text {
            font-size: 0.83rem;
            color: #94A3B8;
            line-height: 1.58;
            margin: 0;
        }
        .footer-bottom {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            padding-top: 14px;
            font-size: 0.78rem;
            color: #94A3B8;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_glass(fig) -> object:
    """Apply translucent dark-glass styling to secondary Plotly charts."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.28)",
        font=dict(color="#E2E8F0"),
        title_font=dict(color="#F8FAFC"),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.14)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.14)"),
    )
    return fig


apply_glassmorphism_theme()


def get_agent() -> DispatcherAgent:
    """Persist one simulated DispatcherAgent in Streamlit session state."""
    if "agent" not in st.session_state:
        st.session_state.agent = DispatcherAgent()
    if "case_counter" not in st.session_state:
        st.session_state.case_counter = 1
    if "last_outcome" not in st.session_state:
        st.session_state.last_outcome = None
    if "waiting_cases" not in st.session_state:
        st.session_state.waiting_cases = []
    if "llm_suggestion" not in st.session_state:
        st.session_state.llm_suggestion = None
    if "view" not in st.session_state:
        st.session_state.view = "landing"
    return st.session_state.agent


def render_footer() -> None:
    """Render the persistent glassmorphism footer section."""
    st.markdown(
        f"""
        <footer class="glass-footer">
            <div class="footer-grid">
                <div>
                    <div class="footer-heading">🚑 AI Ambulance Dispatcher</div>
                    <p class="footer-text">
                        An educational Artificial Intelligence term project showcasing classical
                        syllabus techniques — search, logic inference, ontology, CSPs, planning,
                        Bayesian sampling, and entropy decision trees — on a simulated city.
                    </p>
                </div>
                <div>
                    <div class="footer-heading">Platform Sections</div>
                    <p class="footer-text">
                        • Dispatch Console &amp; Live Map<br>
                        • Multi-Patient Priority Queue<br>
                        • 8-Algorithm Search Comparison<br>
                        • Decision Tree, Rules &amp; Ontology
                    </p>
                </div>
                <div>
                    <div class="footer-heading">Tech &amp; Safety</div>
                    <p class="footer-text">
                        • Python · Streamlit · Plotly · NetworkX<br>
                        • scikit-learn (entropy) · pytest<br>
                        • Offline-first · Fixed seed 42<br>
                        • Optional Gemini symptom helper
                    </p>
                </div>
            </div>
            <div class="footer-bottom">
                <span>⚠ {DISCLAIMER}</span>
                <span>AI Course Term Project · Simulated City &amp; Synthetic Data Only</span>
            </div>
        </footer>
        """,
        unsafe_allow_html=True,
    )


def render_landing_page(agent: DispatcherAgent) -> None:
    """Render the full glassmorphic landing page from hero through footer."""
    n_junctions = len(agent.graph.node_ids())
    n_roads = len(agent.graph.list_roads())
    n_ambs = len(agent.ambulances)
    n_hosps = len(agent.hospitals)
    acc_pct = f"{agent.tree_model.accuracy * 100:.1f}%"

    # Hero Section
    st.markdown(
        f"""
        <div class="landing-hero">
            <span class="glass-disclaimer">⚠ {DISCLAIMER}</span>
            <h1 class="landing-title">AI Ambulance Dispatcher</h1>
            <p class="landing-subtitle">
                Our AI system helps send the right ambulance to the right patient and hospital
                as quickly as possible, using a simulated city — with transparent, explainable
                decisions at every step.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta_l, cta_mid1, cta_mid2, cta_r = st.columns([1.2, 1.3, 1.3, 1.2])
    if cta_mid1.button("🚀 Launch Live Dispatcher", type="primary", width="stretch"):
        st.session_state.view = "app"
        st.rerun()
    if cta_mid2.button("🔄 Reset City Simulation", width="stretch"):
        agent.reset_city()
        st.session_state.last_outcome = None
        st.session_state.waiting_cases = []
        st.success("City reset to default open roads, free units, and full bed counts.")

    # Live KPI Strip
    st.markdown(
        """
        <div class="landing-section-title">Live Simulation Snapshot</div>
        <div class="landing-section-sub">Generated deterministically with fixed random seed 42 (fictional city only).</div>
        """,
        unsafe_allow_html=True,
    )
    k1, k2, k3, k4 = st.columns(4)
    stats = [
        (f"{n_junctions} / {n_roads}", "Junctions / Two-Way Roads"),
        (f"{n_ambs} Units", "ALS & BLS Fleet (3 each)"),
        (f"{n_hosps} Hospitals", "Emergency & Speciality Beds"),
        (acc_pct, "Entropy Tree (Synthetic Data*)"),
    ]
    for col, (val, lbl) in zip((k1, k2, k3, k4), stats):
        col.markdown(
            f"""
            <div class="glass-stat-card">
                <div class="glass-stat-value">{val}</div>
                <div class="glass-stat-label">{lbl}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.caption("*Synthetic accuracy is measured solely on `triage.csv` for learning and shows nothing about real medical accuracy.")

    # How It Works Pipeline
    st.markdown(
        """
        <div class="landing-section-title">How Dispatch Works</div>
        <div class="landing-section-sub">Every case moves through five explainable stages in under a second.</div>
        """,
        unsafe_allow_html=True,
    )
    p_cols = st.columns(5)
    pipeline = [
        ("STEP 1", "Patient Intake", "Choose junction, age group, and symptoms. Optional LLM helper parses free text with your confirmation."),
        ("STEP 2", "Safety-First Triage", "Forward chaining + entropy decision tree take the higher urgency. Danger signs are always Critical."),
        ("STEP 3", "CSP Assignment", "Backtracking with forward checking picks a free, suitable ambulance and speciality hospital with a bed."),
        ("STEP 4", "A* Live Routing", "Plain-Python A* avoids blocked roads and traffic multipliers with an admissible straight-line heuristic."),
        ("STEP 5", "Plan & Explain", "4-phase HTN plan with re-planning on blocks, backward proof tree, Bayesian condition bars, and rejection logs."),
    ]
    for col, (badge, title, desc) in zip(p_cols, pipeline):
        col.markdown(
            f"""
            <div class="glass-step-card">
                <span class="step-badge">{badge}</span>
                <div class="step-title">{title}</div>
                <div class="step-desc">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Preview City Map on Landing Page
    st.markdown(
        """
        <div class="landing-section-title">Explore the Simulated City</div>
        <div class="landing-section-sub">Hover over roads, junctions, ambulances, and hospitals to inspect distances, traffic, and beds.</div>
        """,
        unsafe_allow_html=True,
    )
    st.plotly_chart(
        build_city_map(
            agent.graph,
            ambulances=agent.ambulances,
            hospitals=agent.hospitals,
            title="SimCity Metro — Live Road Network Preview (10 km × 10 km)",
        ),
        width="stretch",
    )

    # Syllabus Modules Grid (Modules I–X)
    st.markdown(
        """
        <div class="landing-section-title">Inside the AI Engine (Syllabus Modules I–X)</div>
        <div class="landing-section-sub">Strictly classical AI algorithms written in plain Python — no black-box neural networks or hidden path-finders.</div>
        """,
        unsafe_allow_html=True,
    )
    modules = [
        ("Module I", "Goal-Based Agent & PEAS", "Connects sensors, state, safety checks, and optional offline-safe Gemini intake."),
        ("Module II", "Uninformed Search", "BFS, UCS, Depth-Limited, and Iterative Deepening written from scratch."),
        ("Module III", "Informed Search", "Optimal A* live routing plus Greedy Best-First, Hill Climbing, and Beam Search."),
        ("Module IV", "CSP Backtracking", "Node consistency and forward checking for ambulance suitability and bed capacity."),
        ("Module V", "Logical Inference", "Forward chaining assigns urgency; backward chaining proves why it holds."),
        ("Module VI", "Frames & Ontology", "Single-parent is_a hierarchy for symptoms, danger signs, specialities, and ALS/BLS."),
        ("Module VII", "Hierarchical Planning", "Decomposes go-to-patient, stabilise, transport, and handover with re-planning."),
        ("Module VIII", "Bayesian Network", "Plain-Python likelihood weighting (2,000 samples) over likely conditions."),
        ("Module IX", "Decision Tree Learning", "scikit-learn DecisionTreeClassifier with criterion='entropy' (information gain)."),
        ("Module X", "AI in Healthcare", "Documented case study, ethics note, privacy guardrails, and honest limitations."),
    ]
    for row_start in (0, 5):
        mcols = st.columns(5)
        for col, (tag, title, desc) in zip(mcols, modules[row_start : row_start + 5]):
            col.markdown(
                f"""
                <div class="glass-module-card">
                    <div class="mod-tag">{tag}</div>
                    <div class="mod-title">{title}</div>
                    <div class="mod-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Safety & Privacy Pillars
    st.markdown(
        """
        <div class="landing-section-title">Safety, Privacy &amp; Explainability</div>
        <div class="landing-section-sub">Built to keep humans in control and explain every single choice honestly.</div>
        """,
        unsafe_allow_html=True,
    )
    s1, s2, s3 = st.columns(3)
    pillars = [
        ("🛡 Safety-First Triage", "Final urgency is always max(rules, tree). Danger signs — not breathing, unconscious, severe bleeding — are guaranteed Critical."),
        ("🔒 Offline & Private", "Works 100% offline with zero API key. Optional LLM intake never receives patient names and only suggests fixed-list symptoms for user confirmation."),
        ("🔍 Transparent Decisions", "Shows exact fired rules, backward-chaining proof trees, tree split questions, Bayesian probabilities, and CSP rejection reasons."),
    ]
    for col, (title, desc) in zip((s1, s2, s3), pillars):
        col.markdown(
            f"""
            <div class="glass-step-card">
                <div class="step-title">{title}</div>
                <div class="step-desc">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Bottom Call-to-Action Banner
    st.markdown(
        """
        <div class="glass-cta-banner">
            <h2 style="margin:0 0 8px 0;color:#F8FAFC;">Ready to run a simulated emergency?</h2>
            <p style="margin:0;color:#CBD5E1;">
                Test stroke triage, block arterial roads, fill hospitals, queue multiple patients,
                and compare all 8 search algorithms side by side.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _, bc_mid, _ = st.columns([1.6, 1.4, 1.6])
    if bc_mid.button("🚑 Open Dispatch Console", type="primary", width="stretch"):
        st.session_state.view = "app"
        st.rerun()

    render_footer()


def next_case_id() -> str:
    cid = f"CASE-{st.session_state.case_counter:03d}"
    st.session_state.case_counter += 1
    return cid


def sync_symptom_checkboxes(selected_ids: List[str]) -> None:
    sel = set(selected_ids)
    for sid in SYMPTOM_IDS:
        st.session_state[f"sym_{sid}"] = sid in sel


agent = get_agent()

# Top glass navigation toggle (Home / Overview ↔ Interactive Dispatcher)
nav_left, nav_right = st.columns([4.2, 1.0])
with nav_right:
    if st.session_state.view == "landing":
        if st.button("Open App →", width="stretch", key="nav_to_app"):
            st.session_state.view = "app"
            st.rerun()
    else:
        if st.button("← Overview", width="stretch", key="nav_to_home"):
            st.session_state.view = "landing"
            st.rerun()

if st.session_state.view == "landing":
    render_landing_page(agent)
    st.stop()

# Persistent glass hero header with disclaimer on every app screen
st.markdown(
    f"""
    <div class="glass-hero">
        <span class="glass-disclaimer">⚠ {DISCLAIMER}</span>
        <h1>🚑 AI Ambulance Dispatcher</h1>
        <p>Our AI system helps send the right ambulance to the right patient and hospital
        as quickly as possible, using a simulated city.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar: Road Traffic, Blocks, Resource Toggles, Reset
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("City & Simulation Controls")
    st.info(DISCLAIMER)

    # Traffic controls
    st.subheader("Road Traffic & Blocks")
    global_traffic = st.slider("Global traffic multiplier", 1.0, 4.0, 1.0, 0.5)
    if st.button("Apply traffic to all roads", width="stretch"):
        agent.graph.set_all_traffic(global_traffic)
        st.success(f"All roads set to {global_traffic:.1f}× traffic.")

    road_options = [
        f"{r['id']} ({r['from']} ↔ {r['to']}, {r['name']})" for r in agent.graph.list_roads()
    ]
    road_ids = [r["id"] for r in agent.graph.list_roads()]
    chosen_idx = st.selectbox(
        "Select a road", range(len(road_options)), format_func=lambda i: road_options[i]
    )
    chosen_road_id = road_ids[chosen_idx]
    road_data = agent.graph.get_road_by_id(chosen_road_id)
    assert road_data is not None
    cur_blocked = bool(road_data[2]["blocked"])
    cur_traffic = float(road_data[2]["traffic_factor"])

    col_b1, col_b2 = st.columns(2)
    if col_b1.button("Block road" if not cur_blocked else "Unblock road", width="stretch"):
        agent.graph.set_road_blocked(chosen_road_id, not cur_blocked)
        if st.session_state.last_outcome is not None:
            st.session_state.last_outcome = agent.replan_outcome(st.session_state.last_outcome)
        st.rerun()
    new_road_tf = col_b2.number_input("Road traffic ×", 1.0, 6.0, cur_traffic, 0.5)
    if st.button("Update selected road traffic", width="stretch"):
        agent.graph.set_road_traffic(chosen_road_id, float(new_road_tf))
        if st.session_state.last_outcome is not None:
            st.session_state.last_outcome = agent.replan_outcome(st.session_state.last_outcome)
        st.rerun()

    blocked_now = sorted(agent.graph.blocked_road_ids())
    if blocked_now:
        st.caption(f"Blocked roads: {', '.join(blocked_now)}")

    if st.button("Re-plan active route now", width="stretch"):
        if st.session_state.last_outcome is not None:
            st.session_state.last_outcome = agent.replan_outcome(st.session_state.last_outcome)
            st.rerun()

    with st.expander("Fleet & Hospital Controls (test edge cases)"):
        st.caption("Toggle ambulances busy/free or set free beds to zero.")
        for amb in agent.ambulances:
            is_busy = st.checkbox(
                f"{amb.id} ({amb.type}) busy",
                value=(amb.status == "busy"),
                key=f"amb_busy_{amb.id}",
            )
            amb.status = "busy" if is_busy else "free"
        st.divider()
        for hosp in agent.hospitals:
            beds = st.number_input(
                f"{hosp.id} free beds (/{hosp.total_beds})",
                min_value=0,
                max_value=hosp.total_beds,
                value=hosp.free_beds,
                step=1,
                key=f"hosp_beds_{hosp.id}",
            )
            hosp.free_beds = int(beds)

    st.divider()
    if st.button("Reset simulation", width="stretch", type="secondary"):
        agent.reset_city()
        st.session_state.last_outcome = None
        st.session_state.waiting_cases = []
        st.session_state.llm_suggestion = None
        st.rerun()

# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab_dispatch, tab_queue, tab_compare, tab_knowledge = st.tabs(
    ["🚑 Dispatch Console", "📋 Multi-Patient Queue", "📊 Search Comparison", "🧠 Model & Rules"]
)

# =========================== TAB 1: DISPATCH ===============================
with tab_dispatch:
    left, right = st.columns([1.05, 1.55], gap="large")

    with left:
        st.subheader("Patient Intake")

        # Optional LLM free-text helper (strictly symptoms only, user confirms)
        with st.expander("Optional: Parse free-text symptoms (LLM)", expanded=False):
            llm_state = "Configured" if is_llm_configured() else "Offline (no API key)"
            st.caption(
                f"Status: **{llm_state}**. Only the symptom text below is sent — "
                "never the patient's name. Suggestions must be confirmed by you."
            )
            free_text = st.text_area(
                "Describe symptoms only",
                placeholder="Example: elderly person with drooping face and slurred speech",
                height=75,
            )
            if st.button("Suggest checklist items", width="stretch"):
                st.session_state.llm_suggestion = parse_free_text_symptoms(free_text)

            sug = st.session_state.llm_suggestion
            if sug is not None:
                if sug.success:
                    labels = [get_symptom_display_name(s) for s in sug.suggested_symptoms]
                    st.success(
                        f"Suggested: {', '.join(labels) if labels else 'none'}"
                        + (f" | Age hint: {sug.suggested_age_group}" if sug.suggested_age_group else "")
                    )
                    if st.button("Confirm & apply to checklist", width="stretch"):
                        sync_symptom_checkboxes(sug.suggested_symptoms)
                        if sug.suggested_age_group:
                            st.session_state["age_group_select"] = sug.suggested_age_group
                        st.rerun()
                else:
                    st.info(sug.error)

        patient_label = st.text_input("Patient name / label (simulated)", value="Patient A")
        junction_ids = agent.graph.node_ids()
        location = st.selectbox(
            "Patient junction",
            junction_ids,
            index=junction_ids.index("J15") if "J15" in junction_ids else 0,
            format_func=lambda jid: f"{jid} — {agent.graph.get_junction(jid)['name']}",
        )
        age_group = st.selectbox("Age group", AGE_GROUPS, index=1, key="age_group_select")

        st.markdown("**Symptoms checklist**")
        grouped: Dict[str, List[str]] = {}
        for sid in SYMPTOM_IDS:
            cat = get_symptom_category(sid).replace("Symptom", "")
            grouped.setdefault(cat, []).append(sid)

        selected_symptoms: List[str] = []
        for cat, sids in grouped.items():
            st.caption(f"**{cat}**")
            cols = st.columns(2)
            for idx, sid in enumerate(sids):
                checked = cols[idx % 2].checkbox(
                    get_symptom_display_name(sid), key=f"sym_{sid}"
                )
                if checked:
                    selected_symptoms.append(sid)

        c_btn1, c_btn2 = st.columns(2)
        reserve_flag = st.checkbox("Mark ambulance busy & reserve bed after dispatch", value=True)
        if c_btn1.button("🚨 Dispatch Ambulance", type="primary", width="stretch"):
            if not selected_symptoms:
                st.error("Select at least one symptom from the checklist.")
            else:
                case = PatientCase(
                    request_id=next_case_id(),
                    patient_label=patient_label.strip() or "Unnamed",
                    location=location,
                    age_group=age_group,
                    symptoms=selected_symptoms,
                )
                st.session_state.last_outcome = agent.dispatch(
                    case, reserve_resources=reserve_flag
                )
                st.rerun()

        if c_btn2.button("➕ Add to Waiting Queue", width="stretch"):
            if not selected_symptoms:
                st.error("Select at least one symptom from the checklist.")
            else:
                st.session_state.waiting_cases.append(
                    PatientCase(
                        request_id=next_case_id(),
                        patient_label=patient_label.strip() or "Unnamed",
                        location=location,
                        age_group=age_group,
                        symptoms=selected_symptoms,
                    )
                )
                st.success(
                    f"Added to waiting queue ({len(st.session_state.waiting_cases)} waiting). "
                    "Open the Multi-Patient Queue tab to dispatch most urgent first."
                )

    with right:
        outcome: DispatchOutcome | None = st.session_state.last_outcome
        leg1 = outcome.assignment.amb_to_patient_path if outcome else None
        leg2 = outcome.assignment.patient_to_hosp_path if outcome else None
        pat_loc = outcome.case.location if outcome else location

        fig = build_city_map(
            agent.graph,
            ambulances=agent.ambulances,
            hospitals=agent.hospitals,
            patient_location=pat_loc,
            leg1_path=leg1,
            leg2_path=leg2,
            title="Live Simulated City Map",
        )
        st.plotly_chart(fig, width="stretch")

        if outcome is not None:
            tr = outcome.triage
            asn = outcome.assignment
            u_color = URGENCY_COLORS.get(tr.final_urgency, "#334155")

            # Status banners for edge cases & re-plans
            if asn.status == "assigned_with_warning":
                st.warning(asn.warning)
            elif asn.status == "queued":
                st.warning(f"**Queued:** {asn.message}")
            elif asn.status == "manual_action":
                st.error(f"**Manual action needed:** {asn.message}")

            if outcome.plan and outcome.plan.replanned:
                if outcome.plan.valid:
                    st.info(f"🔄 {outcome.plan.replan_reason}")
                else:
                    st.error(f"⛔ {outcome.plan.replan_reason}")

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.markdown(
                f"<div class='glass-urgency' style='background:{u_color}26;"
                f"border:1px solid {u_color}99;'>"
                f"<div style='font-size:12px;color:#CBD5E1;'>Final Urgency</div>"
                f"<div style='font-size:21px;font-weight:700;color:{u_color};'>"
                f"{tr.final_urgency}</div></div>",
                unsafe_allow_html=True,
            )
            m2.metric("Ambulance", asn.ambulance.id if asn.ambulance else "None")
            m3.metric("Hospital", asn.hospital.id if asn.hospital else "None")
            eta_str = f"{asn.total_cost:.2f} min" if asn.total_cost < 1e9 else "N/A"
            m4.metric("Total Drive ETA", eta_str)
            m5.metric("Likely Condition", tr.bayes_result.likely_condition.title())

            st.caption(
                f"Rule urgency: **{tr.rule_urgency}** | Decision tree urgency: "
                f"**{tr.tree_urgency}** | Required speciality: **{tr.required_speciality}** | "
                f"Required unit: **{tr.required_ambulance}** | Computed in **{outcome.elapsed_ms:.1f} ms**"
            )

            # Reasons & Explanations
            with st.expander("Why did the AI make these decisions?", expanded=True):
                st.markdown("**Decision Trace (from executed code)**")
                for line in outcome.reasons:
                    st.write(f"- {line}")

                st.markdown("**Backward Chaining Proof (Why this rule urgency?)**")
                st.code("\n".join(tr.proof_lines), language="text")

                c_exp1, c_exp2 = st.columns(2)
                with c_exp1:
                    st.markdown("**Fired Forward-Chaining Rules**")
                    if tr.fired_rules:
                        for rule in tr.fired_rules:
                            st.write(f"- **{rule.id}**: {rule.description}")
                    else:
                        st.write("- Default Low urgency (no escalation rule fired).")

                with c_exp2:
                    st.markdown("**Bayesian Network Condition Probabilities**")
                    bdf = pd.DataFrame(
                        [
                            {"Condition": k.title(), "Probability": v}
                            for k, v in tr.bayes_result.probabilities.items()
                        ]
                    )
                    bfig = px.bar(
                        bdf,
                        x="Condition",
                        y="Probability",
                        range_y=[0, 1],
                        color="Condition",
                        color_discrete_sequence=["#38BDF8", "#FB7185", "#FBBF24", "#2DD4BF"],
                    )
                    bfig.update_layout(
                        height=230, margin=dict(l=10, r=10, t=10, b=10), showlegend=False
                    )
                    style_plotly_glass(bfig)
                    st.plotly_chart(bfig, width="stretch")

                st.markdown("**Decision Tree Split Path (criterion='entropy')**")
                st.caption(agent.tree_model.disclaimer)
                st.write(
                    " → ".join(tr.tree_prediction.decision_path)
                    if tr.tree_prediction.decision_path
                    else "Root leaf."
                )

                c_rej1, c_rej2 = st.columns(2)
                with c_rej1:
                    st.markdown("**Rejected Ambulances (CSP constraints)**")
                    if asn.rejected_ambulances:
                        for rline in asn.rejected_ambulances:
                            st.write(f"- {rline}")
                    else:
                        st.write("- None rejected.")
                with c_rej2:
                    st.markdown("**Rejected Hospitals (CSP constraints)**")
                    if asn.rejected_hospitals:
                        for rline in asn.rejected_hospitals:
                            st.write(f"- {rline}")
                    else:
                        st.write("- None rejected.")

            if outcome.plan is not None:
                with st.expander("Hierarchical Dispatch Plan (Module VII)", expanded=True):
                    pdf = pd.DataFrame(
                        [
                            {
                                "Phase": s.phase,
                                "Action": s.action,
                                "Status": s.status,
                                "Duration (min)": round(s.duration_min, 2),
                                "Details": s.details,
                            }
                            for s in outcome.plan.steps
                        ]
                    )
                    st.dataframe(pdf, width="stretch", hide_index=True)

# =========================== TAB 2: QUEUE & FLEET ==========================
with tab_queue:
    st.subheader("Waiting Patients (Most Urgent First)")
    if st.session_state.waiting_cases:
        wdf = pd.DataFrame(
            [
                {
                    "Request ID": c.request_id,
                    "Label": c.patient_label,
                    "Junction": c.location,
                    "Age": c.age_group,
                    "Symptoms": ", ".join(get_symptom_display_name(s) for s in c.symptoms),
                }
                for c in st.session_state.waiting_cases
            ]
        )
        st.dataframe(wdf, width="stretch", hide_index=True)
        q1, q2 = st.columns(2)
        if q1.button("Dispatch Waiting Queue (Most Urgent First)", type="primary"):
            batch_out = agent.dispatch_batch(st.session_state.waiting_cases, reserve_resources=True)
            st.session_state.waiting_cases = []
            st.session_state.last_batch = batch_out
            st.rerun()
        if q2.button("Clear waiting list"):
            st.session_state.waiting_cases = []
            st.rerun()
    else:
        st.info("No waiting patients staged. Use **Add to Waiting Queue** on the Dispatch tab.")

    if "last_batch" in st.session_state and st.session_state.last_batch:
        st.markdown("**Last Batch Dispatch Order**")
        bdf = pd.DataFrame(
            [
                {
                    "Order": i + 1,
                    "Request": o.case.request_id,
                    "Patient": o.case.patient_label,
                    "Urgency": o.triage.final_urgency,
                    "Status": o.assignment.status,
                    "Ambulance": o.assignment.ambulance.id if o.assignment.ambulance else "-",
                    "Hospital": o.assignment.hospital.id if o.assignment.hospital else "-",
                    "ETA (min)": round(o.assignment.total_cost, 2)
                    if o.assignment.total_cost < 1e9
                    else None,
                }
                for i, o in enumerate(st.session_state.last_batch)
            ]
        )
        st.dataframe(bdf, width="stretch", hide_index=True)

    st.divider()
    c_f1, c_f2 = st.columns(2)
    with c_f1:
        st.subheader("Ambulance Fleet")
        adf = pd.DataFrame(
            [
                {
                    "ID": a.id,
                    "Name": a.name,
                    "Type": a.type,
                    "Location": a.location,
                    "Status": a.status,
                }
                for a in agent.ambulances
            ]
        )
        st.dataframe(adf, width="stretch", hide_index=True)
    with c_f2:
        st.subheader("Hospitals")
        hdf = pd.DataFrame(
            [
                {
                    "ID": h.id,
                    "Name": h.name,
                    "Location": h.location,
                    "Free Beds": f"{h.free_beds}/{h.total_beds}",
                    "Specialities": ", ".join(h.specialities),
                }
                for h in agent.hospitals
            ]
        )
        st.dataframe(hdf, width="stretch", hide_index=True)

    if agent.priority_queue:
        st.subheader("Queued Patients (Waiting for Free Ambulance)")
        pqdf = pd.DataFrame(
            [
                {
                    "Request": o.case.request_id,
                    "Patient": o.case.patient_label,
                    "Urgency": o.triage.final_urgency,
                    "Reason": o.assignment.message,
                }
                for o in agent.priority_queue
            ]
        )
        st.dataframe(pqdf, width="stretch", hide_index=True)

# ======================== TAB 3: SEARCH COMPARISON =========================
with tab_compare:
    st.subheader("Compare All 8 Search Algorithms (Modules II & III)")
    jids = agent.graph.node_ids()
    sc1, sc2, sc3 = st.columns([1, 1, 1])
    src = sc1.selectbox("Start junction", jids, index=0)
    dst = sc2.selectbox("Goal junction", jids, index=len(jids) - 1)
    overlay_algo = sc3.selectbox("Highlight route on map", list(ALGORITHMS.keys()), index=5)

    results = compare_algorithms(agent.graph, src, dst)
    cdf = pd.DataFrame(
        [
            {
                "Algorithm": r.algorithm,
                "Found": r.found,
                "Travel Time (min)": round(r.cost, 2) if r.found else None,
                "Hops": max(0, len(r.path) - 1) if r.found else None,
                "Nodes Expanded": r.nodes_expanded,
                "Runtime (ms)": round(r.runtime_ms, 3),
                "Notes": r.notes,
            }
            for r in results
        ]
    )
    st.dataframe(cdf, width="stretch", hide_index=True)

    cc1, cc2 = st.columns(2)
    with cc1:
        found_df = cdf[cdf["Found"] == True]  # noqa: E712
        if not found_df.empty:
            fig_cost = px.bar(
                found_df,
                x="Algorithm",
                y="Travel Time (min)",
                title="Route Travel Time (lower is faster)",
                color_discrete_sequence=["#38BDF8"],
            )
            style_plotly_glass(fig_cost)
            st.plotly_chart(fig_cost, width="stretch")
    with cc2:
        fig_exp = px.bar(
            cdf,
            x="Algorithm",
            y="Nodes Expanded",
            title="Nodes Expanded (lower is fewer)",
            color_discrete_sequence=["#FB7185"],
        )
        style_plotly_glass(fig_exp)
        st.plotly_chart(fig_exp, width="stretch")

    sel_res = run_search(overlay_algo, agent.graph, src, dst)
    st.plotly_chart(
        build_city_map(
            agent.graph,
            comparison_path=sel_res.path if sel_res.found else None,
            comparison_label=f"{sel_res.algorithm} ({sel_res.cost:.2f} min)"
            if sel_res.found
            else f"{sel_res.algorithm} (no route)",
            title=f"{sel_res.algorithm} Route: {src} → {dst}",
        ),
        width="stretch",
    )

# ======================== TAB 4: MODEL & KNOWLEDGE =========================
with tab_knowledge:
    st.subheader("Decision Tree Evaluation (Module IX)")
    tm = agent.tree_model
    st.warning(tm.disclaimer)
    km1, km2, km3, km4 = st.columns(4)
    km1.metric("Criterion", tm.model.criterion)
    km2.metric("Synthetic Test Accuracy", f"{tm.accuracy:.2%}")
    km3.metric("Macro F1", f"{tm.macro_f1:.3f}")
    km4.metric("Train / Test Rows", f"{tm.train_size} / {tm.test_size}")

    cm_df = pd.DataFrame(tm.confusion, index=tm.classes, columns=tm.classes)
    cm_fig = px.imshow(
        cm_df,
        text_auto=True,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        title="Confusion Matrix (Synthetic Holdout Set)",
        color_continuous_scale="Tealgrn",
    )
    style_plotly_glass(cm_fig)
    st.plotly_chart(cm_fig, width="content")

    st.subheader("Production Rules (Module V)")
    rdf = pd.DataFrame(
        [
            {
                "Rule ID": r.id,
                "Conditions": " AND ".join(f"{k}={v}" for k, v in r.conditions),
                "Conclusion": f"{r.conclusion[0]} = {r.conclusion[1]}",
                "Description": r.description,
            }
            for r in RULES
        ]
    )
    st.dataframe(rdf, width="stretch", hide_index=True)

    st.subheader("Symptom Ontology (Module VI)")
    odf = pd.DataFrame(
        [
            {
                "Symptom ID": sid,
                "Display Name": get_symptom_display_name(sid),
                "Category (is_a)": get_symptom_category(sid),
            }
            for sid in SYMPTOM_IDS
        ]
    )
    st.dataframe(odf, width="stretch", hide_index=True)

# Persistent glass footer at the bottom of the interactive workspace too
render_footer()
