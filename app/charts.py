"""Interactive Plotly chart builders styled to match the Figma dark analytics theme."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

_BG_TRANSPARENT = "rgba(0,0,0,0)"
_GRID_COLOR = "#1e293b"
_TEXT_MUTED = "#64748b"
_TEXT_LIGHT = "#cbd5e1"
_TEAL = "#10b981"
_TEAL_BRIGHT = "#2dd4bf"
_RED = "#ef4444"
_AMBER = "#f59e0b"
_BLUE = "#38bdf8"


def _apply_dark_layout(fig: go.Figure, height: int = 380, margin: dict[str, int] | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=margin or dict(l=12, r=16, t=28, b=16),
        paper_bgcolor=_BG_TRANSPARENT,
        plot_bgcolor=_BG_TRANSPARENT,
        font=dict(family="Inter, sans-serif", color=_TEXT_LIGHT, size=12),
        hoverlabel=dict(bgcolor="#0d131e", bordercolor="#334155", font=dict(color="#f8fafc", size=12)),
    )
    return fig


def build_market_trend_area_chart(df: pd.DataFrame, symbol: str, name: str) -> go.Figure:
    """Build the clean emerald area/line chart shown in Market Overview."""
    fig = go.Figure()
    if df.empty:
        return _apply_dark_layout(fig, height=340)

    y_min = float(df["Close"].min())
    y_max = float(df["Close"].max())
    pad = max((y_max - y_min) * 0.08, y_max * 0.01, 0.01)
    baseline = max(0.0, y_min - pad)

    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=[baseline] * len(df),
            mode="lines",
            line=dict(width=0, color="rgba(0,0,0,0)"),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Close"],
            name=f"{symbol} Close",
            mode="lines",
            line=dict(color=_TEAL, width=2.4),
            fill="tonexty",
            fillcolor="rgba(16, 185, 129, 0.16)",
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Close: LKR %{y:,.2f}<extra></extra>",
        )
    )

    _apply_dark_layout(fig, height=330, margin=dict(l=8, r=14, t=12, b=12))
    fig.update_layout(showlegend=False, hovermode="x unified")
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        tickfont=dict(color=_TEXT_MUTED, size=11),
        linecolor=_GRID_COLOR,
    )
    fig.update_yaxes(
        range=[baseline, y_max + pad * 0.6],
        showgrid=True,
        gridcolor=_GRID_COLOR,
        gridwidth=1,
        griddash="dot",
        zeroline=False,
        tickfont=dict(color=_TEXT_MUTED, size=11),
        tickformat=",.2f" if y_max < 50 else ",.0f",
    )
    return fig


def build_price_chart(
    df: pd.DataFrame,
    symbol: str,
    chart_type: str = "Candlestick",
    show_ma: bool = True,
) -> go.Figure:
    """Build interactive Candlestick / Close Line + 10D/30D MA + Volume subplot."""
    plot_df = df.copy()
    plot_df["MA10"] = plot_df["Close"].rolling(10).mean()
    plot_df["MA30"] = plot_df["Close"].rolling(30).mean()

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.74, 0.26],
    )

    if chart_type == "Candlestick":
        fig.add_trace(
            go.Candlestick(
                x=plot_df["Date"],
                open=plot_df["Open"],
                high=plot_df["High"],
                low=plot_df["Low"],
                close=plot_df["Close"],
                name=symbol,
                increasing_line_color=_TEAL,
                decreasing_line_color=_RED,
                increasing_fillcolor="rgba(16, 185, 129, 0.7)",
                decreasing_fillcolor="rgba(239, 68, 68, 0.7)",
            ),
            row=1,
            col=1,
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=plot_df["Date"],
                y=plot_df["Close"],
                mode="lines",
                name=f"{symbol} Close",
                line=dict(color=_TEAL_BRIGHT, width=2.2),
                hovertemplate="%{x|%Y-%m-%d}<br>Close: LKR %{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    if show_ma:
        fig.add_trace(
            go.Scatter(
                x=plot_df["Date"],
                y=plot_df["MA10"],
                mode="lines",
                name="10D MA",
                line=dict(color=_AMBER, width=1.5),
                hovertemplate="10D MA: LKR %{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=plot_df["Date"],
                y=plot_df["MA30"],
                mode="lines",
                name="30D MA",
                line=dict(color=_BLUE, width=1.5, dash="dot"),
                hovertemplate="30D MA: LKR %{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    vol_colors = [
        "rgba(16, 185, 129, 0.6)" if c >= o else "rgba(239, 68, 68, 0.6)"
        for o, c in zip(plot_df["Open"], plot_df["Close"])
    ]
    fig.add_trace(
        go.Bar(
            x=plot_df["Date"],
            y=plot_df["Volume"],
            name="Volume",
            marker_color=vol_colors,
            hovertemplate="%{x|%Y-%m-%d}<br>Vol: %{y:,.0f}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    _apply_dark_layout(fig, height=460, margin=dict(l=12, r=12, t=28, b=12))
    fig.update_layout(
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=11)),
    )
    fig.update_xaxes(showgrid=False, linecolor=_GRID_COLOR, tickfont=dict(color=_TEXT_MUTED))
    fig.update_yaxes(title_text="Price (LKR)", gridcolor=_GRID_COLOR, griddash="dot", row=1, col=1)
    fig.update_yaxes(title_text="Volume", gridcolor=_GRID_COLOR, griddash="dot", row=2, col=1)
    return fig


def build_direction_prob_chart(forecasts: list[dict[str, Any]]) -> go.Figure:
    """Horizontal bar chart comparing P(UP) across all 11 stocks."""
    df = pd.DataFrame(forecasts).sort_values("prob_up", ascending=True)
    colors = [_TEAL if lbl == "UP" else _RED for lbl in df["direction_label"]]
    fig = go.Figure(
        go.Bar(
            y=df["symbol"],
            x=df["prob_up"] * 100.0,
            orientation="h",
            marker_color=colors,
            text=[f"{v * 100:.1f}%" for v in df["prob_up"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>P(UP): %{x:.1f}%<extra></extra>",
        )
    )
    fig.add_vline(x=50.0, line_dash="dash", line_color="#64748b", line_width=1.3)
    _apply_dark_layout(fig, height=380, margin=dict(l=12, r=36, t=24, b=16))
    fig.update_xaxes(title_text="Predicted P(UP) (%)", range=[0, 100], gridcolor=_GRID_COLOR, griddash="dot")
    fig.update_yaxes(showgrid=False)
    return fig


def build_risk_ranking_chart(forecasts: list[dict[str, Any]]) -> go.Figure:
    """Horizontal bar chart ranking HAR next-day intraday risk across 11 stocks."""
    df = pd.DataFrame(forecasts).sort_values("predicted_risk_range", ascending=True)
    color_map = {"Low": _TEAL, "Medium": _AMBER, "High": _RED}
    colors = [color_map.get(lvl, _BLUE) for lvl in df["risk_level"]]
    fig = go.Figure(
        go.Bar(
            y=df["symbol"],
            x=df["predicted_risk_range"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.4f} ({lvl})" for v, lvl in zip(df["predicted_risk_range"], df["risk_level"])],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>HAR Risk Range: %{x:.4f}<extra></extra>",
        )
    )
    max_val = float(df["predicted_risk_range"].max()) if not df.empty else 0.05
    _apply_dark_layout(fig, height=390, margin=dict(l=12, r=60, t=24, b=16))
    fig.update_xaxes(
        title_text="Predicted Intraday Range (High - Low) / Close",
        range=[0, max_val * 1.25],
        gridcolor=_GRID_COLOR,
        griddash="dot",
    )
    fig.update_yaxes(showgrid=False)
    return fig


def build_feature_importance_chart(perm_importance: dict[str, dict[str, float]]) -> go.Figure:
    """Horizontal bar chart of hold-out permutation feature importance."""
    rows = [
        {"feature": feat, "mean": vals["mean"], "std": vals["std"]}
        for feat, vals in perm_importance.items()
    ]
    df = pd.DataFrame(rows).sort_values("mean", ascending=True)
    colors = [_TEAL if m > 0 else "#475569" for m in df["mean"]]

    fig = go.Figure(
        go.Bar(
            y=df["feature"],
            x=df["mean"],
            error_x=dict(type="data", array=df["std"], visible=True, color="#64748b"),
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}: %{x:+.5f}<extra>Perm. Importance</extra>",
        )
    )
    fig.add_vline(x=0.0, line_dash="dash", line_color="#64748b", line_width=1)
    _apply_dark_layout(fig, height=390, margin=dict(l=12, r=16, t=40, b=16))
    fig.update_layout(title=dict(text="Hold-Out Permutation Feature Importance", font=dict(size=14)))
    fig.update_xaxes(title_text="Mean Balanced Accuracy Drop", gridcolor=_GRID_COLOR, griddash="dot")
    fig.update_yaxes(showgrid=False)
    return fig


def build_confusion_matrix_chart(cm: list[list[int]], labels: list[str]) -> go.Figure:
    """Heatmap of the hold-out direction confusion matrix."""
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=[f"Pred {lbl}" for lbl in labels],
            y=[f"Actual {lbl}" for lbl in labels],
            colorscale=[[0.0, "#0f172a"], [0.5, "#0f766e"], [1.0, "#2dd4bf"]],
            text=cm,
            texttemplate="%{text}",
            textfont=dict(size=16, color="#f8fafc"),
            showscale=False,
            hovertemplate="%{y}<br>%{x}: %{z} days<extra></extra>",
        )
    )
    _apply_dark_layout(fig, height=390, margin=dict(l=12, r=12, t=40, b=16))
    fig.update_layout(title=dict(text="Hold-Out Confusion Matrix", font=dict(size=14)))
    fig.update_yaxes(autorange="reversed")
    return fig


def build_all_stocks_comparison_chart(summary_df: pd.DataFrame) -> go.Figure:
    """Two-panel comparison across all 11 S&P SL20 stocks."""
    df_dir = summary_df.sort_values("rf_acc", ascending=True)
    df_risk = summary_df.sort_values("har_r2_vs_hist", ascending=True)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Direction: RF Accuracy vs. Majority Baseline (%)",
            "Risk (HAR): Out-of-Sample R² vs. Historical Mean",
        ),
        horizontal_spacing=0.12,
    )

    fig.add_trace(
        go.Bar(
            y=df_dir["symbol"],
            x=df_dir["rf_acc"] * 100.0,
            name="RF Accuracy (%)",
            orientation="h",
            marker_color=_BLUE,
            hovertemplate="%{y}: %{x:.1f}%<extra>RF Accuracy</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            y=df_dir["symbol"],
            x=df_dir["maj_acc"] * 100.0,
            name="Majority Baseline (%)",
            orientation="h",
            marker_color="#475569",
            hovertemplate="%{y}: %{x:.1f}%<extra>Majority Baseline</extra>",
        ),
        row=1,
        col=1,
    )

    sig_mask = df_risk["har_dm_hist_p_holm"] < 0.05
    risk_colors = [_TEAL if sig else "#64748b" for sig in sig_mask]
    fig.add_trace(
        go.Bar(
            y=df_risk["symbol"],
            x=df_risk["har_r2_vs_hist"],
            name="HAR OOS R² (Teal = Holm p < 0.05)",
            orientation="h",
            marker_color=risk_colors,
            hovertemplate="%{y}: R² = %{x:.3f}<extra>HAR Risk</extra>",
        ),
        row=1,
        col=2,
    )

    _apply_dark_layout(fig, height=440, margin=dict(l=12, r=12, t=56, b=16))
    fig.update_layout(
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="center", x=0.5),
    )
    fig.update_xaxes(title_text="Hold-Out Accuracy (%)", range=[0, 75], gridcolor=_GRID_COLOR, griddash="dot", row=1, col=1)
    fig.update_xaxes(title_text="Out-of-Sample R²", gridcolor=_GRID_COLOR, griddash="dot", row=1, col=2)
    return fig
