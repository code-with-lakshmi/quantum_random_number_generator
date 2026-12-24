"""Dark navy, electric cyan, and quantum purple scientific UI theme helpers."""

from __future__ import annotations

import html
import streamlit as st

COLORS = {
    "bg_deep": "#060b19",
    "bg_surface": "#0c1428",
    "bg_card": "rgba(15, 25, 48, 0.88)",
    "border": "rgba(0, 212, 255, 0.22)",
    "cyan": "#00d4ff",
    "purple": "#a855f7",
    "purple_deep": "#7c3aed",
    "text_primary": "#f1f5f9",
    "text_secondary": "#94a3b8",
    "text_muted": "#64748b",
    "success": "#10b981",
    "warning": "#f59e0b",
    "danger": "#ef4444",
    "info": "#38bdf8",
}

LOGO_SVG = (
    '<svg width="36" height="36" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="qlab_grad" x1="0" y1="0" x2="40" y2="40" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#00d4ff"/><stop offset="100%" stop-color="#a855f7"/>'
    '</linearGradient></defs>'
    '<rect x="2" y="2" width="36" height="36" rx="10" fill="#0c1428" stroke="url(#qlab_grad)" stroke-width="2"/>'
    '<ellipse cx="20" cy="20" rx="13" ry="6" transform="rotate(-30 20 20)" stroke="#00d4ff" stroke-width="1.6" stroke-opacity="0.9"/>'
    '<ellipse cx="20" cy="20" rx="13" ry="6" transform="rotate(30 20 20)" stroke="#a855f7" stroke-width="1.6" stroke-opacity="0.9"/>'
    '<circle cx="20" cy="20" r="3.2" fill="url(#qlab_grad)"/>'
    '<circle cx="30" cy="14" r="1.8" fill="#00d4ff"/>'
    '<circle cx="10" cy="26" r="1.8" fill="#a855f7"/>'
    '</svg>'
)


def inject_theme() -> None:
    """Inject the custom dark scientific research theme CSS into Streamlit."""
    st.markdown(
        """
        <style>
        /* Main app background */
        .stApp {
            background: radial-gradient(circle at 12% 10%, rgba(0, 212, 255, 0.08), transparent 35%),
                        radial-gradient(circle at 88% 15%, rgba(168, 85, 247, 0.10), transparent 38%),
                        linear-gradient(180deg, #060b19 0%, #091124 100%);
            color: #f1f5f9;
        }

        /* Compact top spacing */
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #070d1e 0%, #0b132b 100%);
            border-right: 1px solid rgba(0, 212, 255, 0.18);
        }

        section[data-testid="stSidebar"] .stMarkdown p,
        section[data-testid="stSidebar"] label {
            color: #cbd5e1;
        }

        /* Navigation active item accent */
        section[data-testid="stSidebar"] a[aria-current="page"] {
            background: linear-gradient(90deg, rgba(0, 212, 255, 0.18), rgba(168, 85, 247, 0.12)) !important;
            border-left: 3px solid #00d4ff !important;
            border-radius: 6px;
        }

        /* Brand block */
        .qlab-brand {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 0.4rem 0.2rem 0.9rem 0.2rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.16);
            margin-bottom: 0.85rem;
        }
        .qlab-brand-title {
            font-size: 1.05rem;
            font-weight: 700;
            letter-spacing: 0.01em;
            background: linear-gradient(90deg, #00d4ff, #a855f7);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            line-height: 1.15;
        }
        .qlab-brand-sub {
            font-size: 0.72rem;
            color: #94a3b8;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-top: 2px;
        }

        /* Page hero header */
        .qlab-hero {
            background: linear-gradient(135deg, rgba(12, 22, 46, 0.92), rgba(20, 18, 52, 0.86));
            border: 1px solid rgba(0, 212, 255, 0.22);
            border-radius: 16px;
            padding: 1.35rem 1.65rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 30px rgba(0, 0, 0, 0.32);
        }
        .qlab-hero-eyebrow {
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.11em;
            text-transform: uppercase;
            color: #00d4ff;
            margin-bottom: 0.35rem;
        }
        .qlab-hero h1 {
            margin: 0 !important;
            padding: 0 !important;
            font-size: 1.95rem !important;
            font-weight: 800 !important;
            letter-spacing: -0.02em;
            background: linear-gradient(90deg, #f8fafc 0%, #7dd3fc 58%, #c084fc 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .qlab-hero-sub {
            color: #cbd5e1;
            font-size: 0.96rem;
            margin-top: 0.38rem;
            line-height: 1.45;
        }

        /* Metric cards */
        .qlab-card {
            background: linear-gradient(160deg, rgba(14, 24, 48, 0.92), rgba(11, 18, 36, 0.92));
            border: 1px solid rgba(0, 212, 255, 0.20);
            border-radius: 14px;
            padding: 1.0rem 1.1rem;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.28);
            transition: transform 0.15s ease, border-color 0.15s ease;
            height: 100%;
        }
        .qlab-card:hover {
            border-color: rgba(0, 212, 255, 0.48);
            transform: translateY(-1px);
        }
        .qlab-card-purple {
            border-color: rgba(168, 85, 247, 0.28);
        }
        .qlab-card-success {
            border-color: rgba(16, 185, 129, 0.38);
        }
        .qlab-card-warning {
            border-color: rgba(245, 158, 11, 0.38);
        }
        .qlab-card-danger {
            border-color: rgba(239, 68, 68, 0.40);
        }
        .qlab-card-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94a3b8;
            margin-bottom: 0.35rem;
        }
        .qlab-card-value {
            font-size: 1.48rem;
            font-weight: 700;
            color: #f8fafc;
            line-height: 1.18;
            font-variant-numeric: tabular-nums;
        }
        .qlab-card-delta {
            font-size: 0.77rem;
            color: #7dd3fc;
            margin-top: 0.32rem;
        }

        /* Section panel */
        .qlab-panel {
            background: rgba(12, 20, 40, 0.82);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 14px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 1rem;
        }
        .qlab-section-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #e2e8f0;
            margin-bottom: 0.5rem;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        /* Badges */
        .qlab-badge {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.73rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }
        .qlab-badge-pass {
            background: rgba(16, 185, 129, 0.16);
            color: #34d399;
            border: 1px solid rgba(16, 185, 129, 0.45);
        }
        .qlab-badge-fail {
            background: rgba(239, 68, 68, 0.16);
            color: #f87171;
            border: 1px solid rgba(239, 68, 68, 0.45);
        }
        .qlab-badge-inconclusive {
            background: rgba(245, 158, 11, 0.16);
            color: #fbbf24;
            border: 1px solid rgba(245, 158, 11, 0.45);
        }
        .qlab-badge-source {
            background: rgba(0, 212, 255, 0.12);
            color: #38bdf8;
            border: 1px solid rgba(0, 212, 255, 0.35);
        }
        .qlab-badge-purple {
            background: rgba(168, 85, 247, 0.14);
            color: #c084fc;
            border: 1px solid rgba(168, 85, 247, 0.42);
        }

        /* Monospace bitstring / code box */
        .qlab-mono-box {
            background: #050914;
            border: 1px solid rgba(0, 212, 255, 0.24);
            border-radius: 10px;
            padding: 0.75rem 0.95rem;
            font-family: "JetBrains Mono", "Fira Code", Menlo, Monaco, Consolas, monospace;
            font-size: 0.86rem;
            color: #67e8f9;
            word-break: break-all;
            line-height: 1.55;
            letter-spacing: 0.04em;
        }

        /* Pipeline flow steps on About page */
        .qlab-pipeline-step {
            background: linear-gradient(90deg, rgba(0, 212, 255, 0.10), rgba(168, 85, 247, 0.10));
            border: 1px solid rgba(0, 212, 255, 0.28);
            border-radius: 10px;
            padding: 0.62rem 1.0rem;
            text-align: center;
            font-weight: 600;
            color: #f1f5f9;
            max-width: 380px;
            margin: 0 auto;
        }
        .qlab-pipeline-arrow {
            text-align: center;
            color: #00d4ff;
            font-size: 1.1rem;
            line-height: 1.2;
            margin: 2px 0;
        }

        /* Empty state */
        .qlab-empty {
            background: linear-gradient(135deg, rgba(12, 20, 40, 0.85), rgba(22, 16, 48, 0.72));
            border: 1px dashed rgba(0, 212, 255, 0.35);
            border-radius: 16px;
            padding: 2.0rem 1.6rem;
            text-align: center;
            margin: 0.8rem 0 1.2rem 0;
        }
        .qlab-empty h3 {
            color: #e2e8f0;
            margin-bottom: 0.45rem;
        }
        .qlab-empty p {
            color: #94a3b8;
            max-width: 620px;
            margin: 0 auto;
            font-size: 0.93rem;
        }

        /* Buttons */
        .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #00b8e6 0%, #7c3aed 100%);
            border: none;
            color: #ffffff;
            font-weight: 600;
            border-radius: 9px;
            box-shadow: 0 4px 14px rgba(0, 212, 255, 0.22);
            transition: opacity 0.15s ease, transform 0.15s ease;
        }
        .stButton > button[kind="primary"]:hover {
            opacity: 0.93;
            transform: translateY(-1px);
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 9px;
            border: 1px solid rgba(0, 212, 255, 0.28);
            font-weight: 600;
        }

        /* Sidebar status pills */
        .qlab-sidebar-status {
            background: rgba(15, 25, 48, 0.82);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 10px;
            padding: 0.65rem 0.8rem;
            margin-top: 0.5rem;
            font-size: 0.78rem;
            color: #cbd5e1;
        }
        .qlab-sidebar-row {
            display: flex;
            justify-content: space-between;
            padding: 0.16rem 0;
        }

        /* Subtle footer */
        .qlab-footer {
            margin-top: 2.2rem;
            padding-top: 0.7rem;
            border-top: 1px solid rgba(148, 163, 184, 0.14);
            text-align: center;
            font-size: 0.76rem;
            color: #64748b;
            letter-spacing: 0.01em;
        }

        /* Divider polish */
        hr {
            border-color: rgba(148, 163, 184, 0.15) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_brand_sidebar() -> None:
    """Render the Quantum Randomness Lab logo and title in the sidebar."""
    brand_html = (
        '<div class="qlab-brand">'
        f'{LOGO_SVG}'
        '<div class="qlab-brand-title">Quantum Randomness Lab</div>'
        '</div>'
    )
    st.markdown(brand_html, unsafe_allow_html=True)


def render_hero(title: str, subtitle: str, eyebrow: str = "") -> None:
    """Render a consistent gradient hero header at the top of a page."""
    eyebrow_html = f'<div class="qlab-hero-eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else ""
    hero_html = (
        '<div class="qlab-hero">'
        f'{eyebrow_html}'
        f'<h1>{html.escape(title)}</h1>'
        f'<div class="qlab-hero-sub">{html.escape(subtitle)}</div>'
        '</div>'
    )
    st.markdown(hero_html, unsafe_allow_html=True)


def render_metric_card(
    label: str,
    value: str,
    delta: str = "",
    variant: str = "default",
) -> None:
    """Render a styled rounded metric card."""
    variant_cls = {
        "default": "",
        "purple": "qlab-card-purple",
        "success": "qlab-card-success",
        "warning": "qlab-card-warning",
        "danger": "qlab-card-danger",
    }.get(variant, "")
    delta_html = f'<div class="qlab-card-delta">{html.escape(delta)}</div>' if delta else ""
    card_html = (
        f'<div class="qlab-card {variant_cls}">'
        f'<div class="qlab-card-label">{html.escape(label)}</div>'
        f'<div class="qlab-card-value">{html.escape(value)}</div>'
        f'{delta_html}'
        '</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_badge(text: str, kind: str = "source") -> str:
    """Return HTML markup for a status badge."""
    cls = {
        "PASS": "qlab-badge-pass",
        "FAIL": "qlab-badge-fail",
        "INCONCLUSIVE": "qlab-badge-inconclusive",
        "source": "qlab-badge-source",
        "purple": "qlab-badge-purple",
    }.get(kind, "qlab-badge-source")
    return f'<span class="qlab-badge {cls}">{html.escape(text)}</span>'


def render_mono_box(content: str) -> None:
    """Render a dark monospace readout box for bitstrings, hex tokens, or circuit previews."""
    st.markdown(
        f'<div class="qlab-mono-box">{html.escape(content)}</div>',
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str) -> None:
    """Render a styled informative empty-state panel."""
    st.markdown(
        f"""
        <div class="qlab-empty">
            <h3>{html.escape(title)}</h3>
            <p>{html.escape(message)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Render the subtle dark-theme footer at the bottom of the application."""
    st.markdown(
        '<div class="qlab-footer">Quantum simulation using Qiskit. No physical quantum hardware is used.</div>',
        unsafe_allow_html=True,
    )


def format_p_value(p: float | None) -> str:
    """Format a p-value cleanly for cards and tables."""
    if p is None:
        return "N/A"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"
