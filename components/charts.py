"""Interactive Plotly charts styled for the Quantum Randomness Lab dark theme."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from components.styles import COLORS

_BASE_LAYOUT = dict(
    paper_bgcolor="rgba(12, 20, 40, 0.0)",
    plot_bgcolor="rgba(6, 11, 25, 0.72)",
    font=dict(color="#e2e8f0", family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", size=12),
    margin=dict(l=48, r=24, t=70, b=46),
    hoverlabel=dict(bgcolor="#0c1428", bordercolor=COLORS["cyan"], font_color="#f8fafc"),
)


def _apply_axes(fig: go.Figure) -> go.Figure:
    fig.update_xaxes(
        gridcolor="rgba(148, 163, 184, 0.12)",
        zerolinecolor="rgba(148, 163, 184, 0.22)",
        linecolor="rgba(148, 163, 184, 0.25)",
    )
    fig.update_yaxes(
        gridcolor="rgba(148, 163, 184, 0.12)",
        zerolinecolor="rgba(148, 163, 184, 0.22)",
        linecolor="rgba(148, 163, 184, 0.25)",
    )
    return fig


def make_bit_balance_chart(
    count_0: int,
    count_1: int,
    title: str = "0 / 1 Bit Distribution",
    show_expected: bool = True,
) -> go.Figure:
    """Bar chart comparing observed 0 and 1 frequencies vs. expected 50%."""
    total = max(count_0 + count_1, 1)
    pct_0 = 100.0 * count_0 / total
    pct_1 = 100.0 * count_1 / total

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Observed",
            x=["Bit 0", "Bit 1"],
            y=[pct_0, pct_1],
            text=[f"{pct_0:.2f}% ({count_0:,})", f"{pct_1:.2f}% ({count_1:,})"],
            textposition="outside",
            marker=dict(
                color=[COLORS["cyan"], COLORS["purple"]],
                line=dict(color="rgba(255,255,255,0.25)", width=1),
            ),
            width=0.5,
        )
    )
    if show_expected:
        fig.add_trace(
            go.Scatter(
                x=["Bit 0", "Bit 1"],
                y=[50.0, 50.0],
                mode="lines",
                name="Expected 50%",
                line=dict(color="#f8fafc", dash="dash", width=1.5),
                hoverinfo="skip",
            )
        )
    max_y = max(pct_0, pct_1, 55.0)
    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(text=title, font=dict(size=14, color="#f1f5f9"), y=0.95),
        yaxis_title="Percentage (%)",
        yaxis_range=[0, min(115, max_y + 14)],
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        showlegend=show_expected,
        height=345,
    )
    return _apply_axes(fig)


def make_observed_vs_expected_chart(count_0: int, count_1: int, title: str = "Observed vs. Expected Bit Counts") -> go.Figure:
    """Grouped bar chart of observed vs. expected 50/50 raw bit counts."""
    expected = (count_0 + count_1) / 2.0
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Observed",
            x=["Bit 0", "Bit 1"],
            y=[count_0, count_1],
            marker_color=COLORS["cyan"],
            text=[f"{count_0:,}", f"{count_1:,}"],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Expected (50/50)",
            x=["Bit 0", "Bit 1"],
            y=[expected, expected],
            marker_color="rgba(168, 85, 247, 0.72)",
            text=[f"{expected:,.1f}", f"{expected:,.1f}"],
            textposition="outside",
        )
    )
    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(text=title, font=dict(size=14, color="#f1f5f9")),
        barmode="group",
        yaxis_title="Bit Count",
        yaxis_range=[0, max(count_0, count_1, expected, 1) * 1.22],
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=330,
    )
    return _apply_axes(fig)


def make_entropy_gauge(
    entropy: float,
    title: str = "Shannon Entropy (bits/bit)",
    assessment: str | None = None,
) -> go.Figure:
    """Circular Plotly indicator gauge for binary Shannon entropy [0, 1].

    Displays only the measured entropy value, theoretical max (1.0 bit/bit),
    and an optional qualitative assessment (no red negative delta indicator).
    """
    val = float(max(0.0, min(1.0, entropy)))
    if val >= 0.999:
        bar_color = COLORS["success"]
    elif val >= 0.995:
        bar_color = COLORS["cyan"]
    elif val >= 0.950:
        bar_color = COLORS["warning"]
    else:
        bar_color = COLORS["danger"]

    subtitle_text = f"Max theoretical: 1.00000 bit/bit"
    if assessment:
        subtitle_text = f"{assessment} • Max theoretical: 1.00000 bit/bit"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=val,
            number={"valueformat": ".5f", "font": {"color": "#f8fafc", "size": 34}},
            title={
                "text": f"{title}<br><span style='font-size:11px;color:#94a3b8'>{subtitle_text}</span>",
                "font": {"color": "#e2e8f0", "size": 14},
            },
            gauge={
                "axis": {"range": [0, 1], "tickcolor": "#94a3b8", "tickfont": {"color": "#94a3b8"}},
                "bar": {"color": bar_color, "thickness": 0.34},
                "bgcolor": "rgba(15, 25, 48, 0.8)",
                "bordercolor": "rgba(0, 212, 255, 0.25)",
                "steps": [
                    {"range": [0.0, 0.95], "color": "rgba(239, 68, 68, 0.14)"},
                    {"range": [0.95, 0.995], "color": "rgba(245, 158, 11, 0.16)"},
                    {"range": [0.995, 1.00], "color": "rgba(16, 185, 129, 0.18)"},
                ],
                "threshold": {"line": {"color": "#f8fafc", "width": 2}, "thickness": 0.8, "value": 1.0},
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(12, 20, 40, 0.0)",
        font=dict(color="#e2e8f0"),
        margin=dict(l=28, r=28, t=70, b=24),
        height=320,
    )
    return fig


def make_byte_histogram(
    counts: list[int] | np.ndarray,
    num_qubits: int = 8,
    title: str = "Multi-Bit Output Distribution",
    color: str = COLORS["cyan"],
    normalize_pct: bool = False,
    y_max: float | None = None,
) -> go.Figure:
    """Histogram of 2^n multi-bit outcome bins with uniform reference line."""
    arr = np.asarray(counts, dtype=float)
    total = float(arr.sum())
    num_bins = len(arr)
    x = np.arange(num_bins)

    if normalize_pct and total > 0:
        y = 100.0 * arr / total
        expected = 100.0 / num_bins
        y_title = "Frequency (%)"
        exp_label = f"Uniform ({expected:.2f}%)"
    else:
        y = arr
        expected = total / num_bins if num_bins > 0 else 0.0
        y_title = "Observed Count"
        exp_label = f"Expected ({expected:.1f})"

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=x,
            y=y,
            marker_color=color,
            marker_line_width=0,
            opacity=0.88,
            name="Observed",
            hovertemplate="Value: %{x}<br>Observed: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, max(num_bins - 1, 1)],
            y=[expected, expected],
            mode="lines",
            name=exp_label,
            line=dict(color="#f8fafc", dash="dash", width=1.3),
            hoverinfo="skip",
        )
    )
    top_y = y_max if y_max is not None else (float(y.max()) * 1.18 if total > 0 else 1.0)
    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(text=title, font=dict(size=14, color="#f1f5f9"), y=0.95),
        xaxis_title=f"Outcome Integer (0 – {num_bins - 1}, {num_qubits}-bit)",
        yaxis_title=y_title,
        yaxis_range=[0, top_y],
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        height=350,
        showlegend=True,
    )
    return _apply_axes(fig)


def make_pvalue_chart(
    test_names: list[str],
    p_values: list[float | None],
    alpha: float = 0.05,
    title: str = "Hypothesis Test p-values (Log Scale)",
) -> go.Figure:
    """Log-scale bar chart comparing test p-values against significance threshold alpha."""
    valid_names, plot_vals, colors, text_labels = [], [], [], []
    floor = 1e-12
    for name, p in zip(test_names, p_values):
        if p is None or (isinstance(p, float) and math.isnan(p)):
            continue
        valid_names.append(name)
        plot_vals.append(max(p, floor))
        colors.append(COLORS["success"] if p > alpha else COLORS["danger"])
        text_labels.append(f"{p:.2e}" if p < 1e-4 else f"{p:.4f}")

    fig = go.Figure()
    if valid_names:
        fig.add_trace(
            go.Bar(
                x=valid_names,
                y=plot_vals,
                marker_color=colors,
                text=text_labels,
                textposition="outside",
                cliponaxis=False,
                width=0.48,
                name="Observed p-value",
            )
        )
    fig.add_hline(
        y=alpha,
        line_dash="dash",
        line_color=COLORS["warning"],
        line_width=1.6,
        annotation_text=f"α = {alpha:g}",
        annotation_position="top right",
        annotation_font_color=COLORS["warning"],
    )
    p_layout = {**_BASE_LAYOUT, "margin": dict(l=52, r=28, t=86, b=54)}
    fig.update_layout(
        **p_layout,
        title=dict(text=title, font=dict(size=14, color="#f1f5f9"), y=0.95),
        yaxis_type="log",
        yaxis_title="p-value (log scale)",
        yaxis_range=[-12.8, 1.8],
        showlegend=False,
        height=370,
    )
    return _apply_axes(fig)


def make_comparison_balance_chart(
    left_label: str,
    left_pct: tuple[float, float],
    right_label: str,
    right_pct: tuple[float, float],
    title: str = "0 / 1 Balance Comparison",
    right_color: str = COLORS["danger"],
) -> go.Figure:
    """Grouped bar chart comparing two sources' 0/1 percentages."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name=left_label,
            x=["Bit 0", "Bit 1"],
            y=[left_pct[0], left_pct[1]],
            marker_color=COLORS["cyan"],
            text=[f"{left_pct[0]:.2f}%", f"{left_pct[1]:.2f}%"],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.add_trace(
        go.Bar(
            name=right_label,
            x=["Bit 0", "Bit 1"],
            y=[right_pct[0], right_pct[1]],
            marker_color=right_color,
            text=[f"{right_pct[0]:.2f}%", f"{right_pct[1]:.2f}%"],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.add_hline(y=50.0, line_dash="dash", line_color="#f8fafc", line_width=1.2)
    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(text=title, font=dict(size=14, color="#f1f5f9"), y=0.95),
        barmode="group",
        yaxis_title="Percentage (%)",
        yaxis_range=[0, max(*left_pct, *right_pct, 58.0) + 14],
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        height=355,
    )
    return _apply_axes(fig)


def make_ideal_vs_noisy_comparison_chart(
    ideal_pct: tuple[float, float],
    noisy_pct: tuple[float, float],
) -> go.Figure:
    """Grouped bar chart comparing ideal vs. noisy simulator 0/1 balance."""
    return make_comparison_balance_chart(
        "Ideal Simulator",
        ideal_pct,
        "Raw Noisy Simulator",
        noisy_pct,
        title="Ideal vs. Noisy Simulator 0/1 Bit Balance",
        right_color=COLORS["danger"],
    )


def make_dice_histogram(rolls: list[int], sides: int = 6) -> go.Figure:
    """Frequency histogram of rejection-sampled dice rolls vs. expected uniform line."""
    counts = [rolls.count(s) for s in range(1, sides + 1)]
    expected = len(rolls) / sides if sides > 0 else 0.0
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=list(range(1, sides + 1)),
            y=counts,
            marker=dict(
                color=np.linspace(0, 1, sides),
                colorscale=[[0, COLORS["cyan"]], [1, COLORS["purple"]]],
                line=dict(color="rgba(255,255,255,0.2)", width=0.8),
            ),
            text=[str(c) for c in counts],
            textposition="outside",
        )
    )
    fig.add_hline(
        y=expected,
        line_dash="dash",
        line_color="#f8fafc",
        line_width=1.3,
        annotation_text=f"Expected ({expected:.1f})",
        annotation_position="top right",
        annotation_font_color="#cbd5e1",
    )
    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(text=f"{sides}-Sided Quantum Die Distribution ({len(rolls):,} Rolls)", font=dict(size=14, color="#f1f5f9")),
        xaxis_title="Die Face",
        yaxis_title="Observed Rolls",
        yaxis_range=[0, max(counts, default=1) * 1.22],
        xaxis=dict(dtick=1 if sides <= 20 else None),
        showlegend=False,
        height=340,
    )
    return _apply_axes(fig)


def make_benchmark_entropy_chart(audits: list[Any]) -> go.Figure:
    """Compare Shannon entropy across all benchmarked sources."""
    names = [a.source_name for a in audits]
    vals = [a.entropy for a in audits]
    palette = [COLORS["info"], COLORS["success"], COLORS["danger"], COLORS["purple"]]
    fig = go.Figure(
        go.Bar(
            x=names,
            y=vals,
            marker_color=palette[: len(names)],
            text=[f"{v:.5f}" for v in vals],
            textposition="outside",
            width=0.52,
        )
    )
    fig.add_hline(y=1.0, line_dash="dash", line_color="#f8fafc", line_width=1.2)
    min_y = min(vals) if vals else 0.98
    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(text="Shannon Entropy Comparison", font=dict(size=14, color="#f1f5f9")),
        yaxis_title="Entropy (bits/bit)",
        yaxis_range=[min(0.985, min_y - 0.005), 1.003],
        showlegend=False,
        height=340,
    )
    return _apply_axes(fig)


def make_benchmark_balance_chart(audits: list[Any]) -> go.Figure:
    """Compare 0/1 bit balance percentages across benchmark sources."""
    names = [a.source_name for a in audits]
    pct_0 = [a.pct_0 for a in audits]
    pct_1 = [a.pct_1 for a in audits]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="% of 0s", x=names, y=pct_0, marker_color=COLORS["cyan"]))
    fig.add_trace(go.Bar(name="% of 1s", x=names, y=pct_1, marker_color=COLORS["purple"]))
    fig.add_hline(y=50.0, line_dash="dash", line_color="#f8fafc", line_width=1.2)
    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(text="0 / 1 Balance Comparison", font=dict(size=14, color="#f1f5f9")),
        barmode="group",
        yaxis_title="Percentage (%)",
        yaxis_range=[35, 65],
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=340,
    )
    return _apply_axes(fig)


def make_benchmark_pvalue_chart(audits: list[Any], alpha: float = 0.05) -> go.Figure:
    """Log-scale comparison of Chi-Square and Runs Test p-values across sources."""
    names = [a.source_name for a in audits]
    floor = 1e-12
    chi_raw = [a.chi2_p_value for a in audits]
    runs_raw = [a.runs_p_value for a in audits]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Chi-Square p-val",
            x=names,
            y=[max(p, floor) for p in chi_raw],
            marker_color=COLORS["cyan"],
            text=[f"{p:.1e}" if p < 1e-4 else f"{p:.3f}" for p in chi_raw],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.add_trace(
        go.Bar(
            name="Runs Test p-val",
            x=names,
            y=[max(p, floor) for p in runs_raw],
            marker_color=COLORS["purple"],
            text=[f"{p:.1e}" if p < 1e-4 else f"{p:.3f}" for p in runs_raw],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.add_hline(
        y=alpha,
        line_dash="dash",
        line_color=COLORS["danger"],
        line_width=1.5,
        annotation_text=f"α = {alpha:g}",
        annotation_position="top right",
        annotation_font_color=COLORS["danger"],
    )
    bp_layout = {**_BASE_LAYOUT, "margin": dict(l=52, r=28, t=92, b=54)}
    fig.update_layout(
        **bp_layout,
        title=dict(text="Statistical p-value Comparison (Log Scale)", font=dict(size=14, color="#f1f5f9"), y=0.95),
        barmode="group",
        yaxis_type="log",
        yaxis_title="p-value (log scale)",
        yaxis_range=[-12.8, 1.8],
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        height=390,
    )
    return _apply_axes(fig)


def make_extraction_efficiency_chart(ext_stats: dict[str, float]) -> go.Figure:
    """Compare empirical vs. theoretical Von Neumann retention & discarded share."""
    emp = ext_stats["empirical_retention_pct"]
    theo = ext_stats["theoretical_retention_pct"]
    discarded = max(0.0, 100.0 - emp)

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "bar"}, {"type": "domain"}]],
        subplot_titles=("Retention Rate (%)", "Bit Disposition"),
        horizontal_spacing=0.14,
    )
    fig.add_trace(
        go.Bar(
            x=["Empirical", "Theoretical<br>p(1 - p)"],
            y=[emp, theo],
            marker_color=[COLORS["cyan"], COLORS["purple"]],
            text=[f"{emp:.2f}%", f"{theo:.2f}%"],
            textposition="outside",
            cliponaxis=False,
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Pie(
            labels=["Extracted Bits", "Discarded Bits"],
            values=[emp, discarded],
            hole=0.56,
            marker=dict(
                colors=[COLORS["success"], "rgba(148, 163, 184, 0.32)"],
                line=dict(color="#060b19", width=2),
            ),
            textinfo="percent",
            textposition="inside",
            insidetextorientation="horizontal",
            textfont=dict(color="#f8fafc", size=12),
            showlegend=True,
        ),
        row=1,
        col=2,
    )
    fig.update_yaxes(range=[0, max(emp, theo, 25.0) + 12], row=1, col=1)
    eff_layout = {**_BASE_LAYOUT, "margin": dict(l=48, r=48, t=78, b=62)}
    fig.update_layout(
        **eff_layout,
        title=dict(text="Von Neumann Extraction Efficiency", font=dict(size=14, color="#f1f5f9"), y=0.96),
        legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="center", x=0.76),
        height=355,
    )
    return _apply_axes(fig)


def make_pair_counts_chart(pair_counts: dict[str, int]) -> go.Figure:
    """Bar chart showing exact counts of 00, 01, 10, 11 non-overlapping pairs."""
    labels = ["00 (Discard)", "01 → Emit 0", "10 → Emit 1", "11 (Discard)"]
    vals = [pair_counts["00"], pair_counts["01"], pair_counts["10"], pair_counts["11"]]
    colors = ["rgba(148, 163, 184, 0.45)", COLORS["cyan"], COLORS["purple"], "rgba(148, 163, 184, 0.45)"]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=vals,
            marker_color=colors,
            text=[f"{v:,}" for v in vals],
            textposition="outside",
            width=0.55,
        )
    )
    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(text="Non-Overlapping Bit-Pair Breakdown", font=dict(size=14, color="#f1f5f9")),
        yaxis_title="Pair Count",
        yaxis_range=[0, max(vals, default=1) * 1.2],
        showlegend=False,
        height=320,
    )
    return _apply_axes(fig)
