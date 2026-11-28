"""Look and feel: theme colours, Plotly template, CSS, KPI cards and shared chart builders."""
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

BG, CARD, GRID, TEXT, MUTED = "#0B1020", "#121A2E", "#1F2A44", "#E6E9F2", "#8C96B0"
VIOLET, CYAN, PINK, AMBER, GREEN, BLUE, RED, LILAC = (
    "#8B5CF6", "#22D3EE", "#F472B6", "#FBBF24", "#34D399", "#60A5FA", "#F87171", "#C4B5FD")
PALETTE = [VIOLET, CYAN, PINK, AMBER, GREEN, BLUE, RED, LILAC]
FAMILY_ORDER = ["Brake & Safety Systems", "Chassis & Structural", "Electrical Assemblies", "Hydraulic Systems",
                "Powertrain Components", "Precision Machined Parts", "Thermal Management"]
FAMILY_COLORS = dict(zip(FAMILY_ORDER, PALETTE))
CLASS_COLORS = {"Error (fixed)": RED, "Data gap": MUTED, "Supply constraint": AMBER, "Real event (kept)": CYAN}
FORECAST_FILL = "rgba(139,92,246,0.07)"

pio.templates["celeris"] = go.layout.Template(
    layout=dict(
        font=dict(family="Inter, system-ui, sans-serif", color=TEXT, size=13),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=PALETTE,
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickcolor=GRID),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickcolor=GRID),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.02, x=0),
        hoverlabel=dict(bgcolor=CARD, bordercolor=GRID, font=dict(color=TEXT)),
        margin=dict(l=10, r=10, t=40, b=10), title=dict(font=dict(size=15)),
    ))
pio.templates.default = "plotly_dark+celeris"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText {{ font-family: 'Inter', system-ui, sans-serif; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1500px; }}
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, #0E1530 0%, #0B1020 100%);
  border-right: 1px solid {GRID}; }}
.hero {{ background: radial-gradient(1200px 300px at 0% 0%, rgba(139,92,246,.35), transparent 60%),
  radial-gradient(900px 300px at 100% 0%, rgba(34,211,238,.22), transparent 60%), {CARD};
  border: 1px solid {GRID}; border-radius: 18px; padding: 22px 26px; margin-bottom: 18px; }}
.hero h1 {{ font-size: 1.9rem; font-weight: 800; margin: 0 0 4px 0; letter-spacing: -.02em;
  background: linear-gradient(90deg, #FFFFFF, {LILAC}); -webkit-background-clip: text; color: transparent; }}
.hero p {{ color: {MUTED}; margin: 0; font-size: .98rem; }}
.chips {{ margin-top: 12px; display: flex; gap: 8px; flex-wrap: wrap; }}
.chip {{ font-size: .78rem; padding: 4px 10px; border-radius: 999px; border: 1px solid {GRID};
  background: rgba(255,255,255,.03); color: {TEXT}; }}
.chip b {{ color: {CYAN}; font-weight: 600; }}
.kpi {{ background: {CARD}; border: 1px solid {GRID}; border-radius: 16px; padding: 16px 18px;
  height: 100%; position: relative; overflow: hidden; }}
.kpi:before {{ content: ""; position: absolute; inset: 0 0 auto 0; height: 3px;
  background: linear-gradient(90deg, {VIOLET}, {CYAN}); }}
.kpi .lbl {{ color: {MUTED}; font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; font-weight: 600; }}
.kpi .val {{ font-size: 1.75rem; font-weight: 800; margin-top: 4px; letter-spacing: -.02em; }}
.kpi .sub {{ font-size: .82rem; margin-top: 2px; color: {MUTED}; }}
.up {{ color: {GREEN} !important; }} .down {{ color: {RED} !important; }}
.sec {{ margin: 26px 0 6px 0; }}
.sec h3 {{ font-size: 1.12rem; font-weight: 700; margin: 0; }}
.sec p {{ color: {MUTED}; font-size: .88rem; margin: 2px 0 0 0; }}
.note {{ border-left: 3px solid {VIOLET}; background: rgba(139,92,246,.08); padding: 10px 14px;
  border-radius: 8px; color: {TEXT}; font-size: .88rem; margin: 8px 0; }}
.crumb {{ font-size: .95rem; margin: 4px 0 10px 0; }}
.crumb span {{ background: rgba(34,211,238,.1); border: 1px solid rgba(34,211,238,.35); color: {CYAN};
  padding: 3px 10px; border-radius: 999px; margin-right: 6px; }}
.intro {{ background: {CARD}; border: 1px solid {GRID}; border-radius: 14px; padding: 14px 18px; margin: 0 0 14px 0;
  font-size: .97rem; line-height: 1.55; }}
.intro b.t {{ color: {LILAC}; text-transform: uppercase; font-size: .74rem; letter-spacing: .08em; display: block; margin-bottom: 4px; }}
.intro .how {{ color: {MUTED}; margin-top: 6px; font-size: .9rem; }}
.take {{ background: linear-gradient(135deg, rgba(34,211,238,.10), rgba(139,92,246,.10)); border: 1px solid rgba(34,211,238,.35);
  border-radius: 14px; padding: 14px 20px 8px 20px; margin: 14px 0 6px 0; }}
.take .t {{ color: {CYAN}; text-transform: uppercase; font-size: .76rem; letter-spacing: .08em; font-weight: 700; }}
.take ul {{ margin: 6px 0 6px 0; padding-left: 1.1rem; }}
.take li {{ margin: 5px 0; font-size: 1rem; line-height: 1.5; }}
.explain {{ font-size: .9rem; color: {TEXT}; margin: -4px 0 14px 0; line-height: 1.5;
  border-left: 2px solid {GRID}; padding: 4px 0 4px 12px; }}
.explain .k {{ color: {MUTED}; font-weight: 600; }}
[data-testid="stMetricValue"] {{ font-weight: 800; }}
div[data-testid="stDataFrame"] {{ border: 1px solid {GRID}; border-radius: 12px; }}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title, subtitle, chips=()):
    c = "".join(f'<span class="chip">{x}</span>' for x in chips)
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p><div class="chips">{c}</div></div>',
                unsafe_allow_html=True)


def section(title, caption=""):
    st.markdown(f'<div class="sec"><h3>{title}</h3><p>{caption}</p></div>', unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def intro(what, how=None):
    """Plain-language purpose of the page."""
    h = f'<div class="how">👉 {how}</div>' if how else ""
    st.markdown(f'<div class="intro"><b class="t">What this page shows</b>{what}{h}</div>', unsafe_allow_html=True)


def takeaways(items, title="Key takeaways"):
    """Computed, plain-language conclusions. Markdown **bold** is converted to HTML bold."""
    import re
    lis = "".join(f"<li>{re.sub(r'[*][*](.+?)[*][*]', r'<b>\1</b>', i)}</li>" for i in items if i)
    st.markdown(f'<div class="take"><div class="t">💡 {title}</div><ul>{lis}</ul></div>', unsafe_allow_html=True)


def explain(read, shows=None):
    """How to read a chart, and what it tells us."""
    import re
    b = lambda s: re.sub(r"[*][*](.+?)[*][*]", r"<b>\1</b>", s)
    s = f'<span class="k">How to read:</span> {b(read)}'
    if shows:
        s += f'<br><span class="k">What it tells us:</span> {b(shows)}'
    st.markdown(f'<div class="explain">{s}</div>', unsafe_allow_html=True)


def tech(md, title="Technical detail"):
    with st.expander(f"🔧 {title}"):
        st.markdown(md)


GLOSSARY = {
    "Unconstrained demand": "What customers asked for, even when Celeris could not ship it. In stockout months it is "
                            "higher than what was shipped. The forecast predicts this, because the forecast window has no supply limits.",
    "P50 · P10 · P90": "P50 is the central forecast: actual demand should land above it about half the time. P10 is a low "
                       "case (only 1 month in 10 lower), P90 a high case (only 1 in 10 higher). P10–P90 is the likely range.",
    "WAPE": "Weighted absolute percentage error = total forecast miss ÷ total actual demand. 0.28 means the forecast "
            "missed by 28% of volume. Lower is better. Big SKUs count more than small ones.",
    "Bias": "Is the forecast too high (+) or too low (−) overall? Close to 0% is good, even if WAPE is not zero.",
    "Backtest": "A fair test on the past: pretend it is an earlier month, forecast 19 months ahead with only the data known "
                "then, and compare with what actually happened. Done from 3 start points (2024-03, 2024-09, 2025-03).",
    "Seasonal naive": "The simplest sensible forecast: each month equals the same month last year. A good model must beat it.",
    "Horizon": "How many months ahead a forecast is (1 = next month, 19 = the last month of the window).",
    "Intermittent / lumpy": "Series with many months of zero orders. Lumpy ones also have very uneven order sizes. "
                            "Hard to forecast month by month; better planned from total demand.",
    "Stockout": "A month where Celeris could not ship everything customers ordered, so sales understate demand.",
    "Lead / lag": "How many months an economic indicator moves before demand does.",
    "EOL · launch": "End of life: the product stops selling. Launch: a new product starts, often replacing an older one (Replaces_SKU).",
}


def glossary():
    with st.expander("📖 Glossary: what the terms mean"):
        for k, v in GLOSSARY.items():
            st.markdown(f"**{k}**: {v}")


MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def month_name(m):
    return pd.Period(m, "M").strftime("%b %Y")


def strength(r):
    a = abs(r)
    return "weak" if a < 0.2 else "modest" if a < 0.4 else "moderate" if a < 0.6 else "strong"


def kpis(items):
    """items: list of (label, value, sub, direction) with direction in {None, 'up', 'down'}."""
    cols = st.columns(len(items))
    for col, (lbl, val, sub, d) in zip(cols, items):
        cls = {"up": "up", "down": "down"}.get(d, "")
        col.markdown(f'<div class="kpi"><div class="lbl">{lbl}</div><div class="val">{val}</div>'
                     f'<div class="sub {cls}">{sub}</div></div>', unsafe_allow_html=True)


def fmt(x, money=False):
    if x is None or pd.isna(x):
        return "–"
    s = "$" if money else ""
    a = abs(x)
    if a >= 1e9:
        return f"{s}{x / 1e9:.2f}B"
    if a >= 1e6:
        return f"{s}{x / 1e6:.2f}M"
    if a >= 1e3:
        return f"{s}{x / 1e3:.1f}k"
    return f"{s}{x:,.0f}"


def pct(x, signed=True):
    if x is None or pd.isna(x):
        return "–"
    return f"{x:+.1%}" if signed else f"{x:.1%}"


def direction(x, good_if_up=True):
    if x is None or pd.isna(x) or abs(x) < 0.005:
        return None
    return "up" if (x > 0) == good_if_up else "down"


def donut(labels, values, title, colors=None, height=380, center=None, min_label=0.04):
    """Donut chart with the legend below (never over the ring). Only slices of at least `min_label` get a
    percentage label; smaller ones are left unlabelled (still in the legend and the hover) so labels never collide."""
    vals = [float(v) for v in values]
    tot = sum(vals) or 1.0
    fig = go.Figure(go.Pie(
        labels=list(labels), values=vals, hole=0.58, sort=False, direction="clockwise",
        marker=dict(colors=colors or PALETTE, line=dict(color=BG, width=2)),
        text=[f"{v / tot:.0%}" if v / tot >= min_label else "" for v in vals],
        textinfo="text", textposition="outside", automargin=True, insidetextorientation="horizontal",
        hovertemplate="%{label}<br>%{value:,.0f} · %{percent}<extra></extra>"))
    fig.update_layout(
        title=title, height=height, showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=-0.04, xanchor="center", x=0.5, font=dict(size=11)),
        margin=dict(l=30, r=30, t=60, b=10))
    if center:
        fig.add_annotation(text=center, x=0.5, y=0.5, showarrow=False, font=dict(size=15, color=TEXT))
    return fig


def mark_forecast(fig, start="2026-11-01", end="2028-05-31", row=None, col=None):
    """Shade the forecast window and label it, so history and forecast read as one timeline."""
    kw = dict(row=row, col=col) if row else {}
    fig.add_vrect(x0=start, x1=end, fillcolor=FORECAST_FILL, line_width=0, layer="below", **kw)
    fig.add_vline(x=pd.Timestamp(start) - pd.Timedelta(days=15), line=dict(color=VIOLET, width=1.5, dash="dot"), **kw)
    fig.add_annotation(x=start, y=0.99, yref="paper", yanchor="top", text="FORECAST →", showarrow=False, xanchor="left",
                       font=dict(color=LILAC, size=11), bgcolor="rgba(11,16,32,.6)")
    fig.add_annotation(x=pd.Timestamp(start) - pd.Timedelta(days=30), y=0.99, yref="paper", yanchor="top", text="← HISTORY",
                       showarrow=False, xanchor="right", font=dict(color=MUTED, size=11), bgcolor="rgba(11,16,32,.6)")
    return fig


def timeline(hm, fm, revenue=False, show_shipped=True, height=430, title=None):
    """History (unconstrained + shipped) flowing into the forecast (P50 with P10-P90 band)."""
    p = "Rev_" if revenue else ""
    fig = go.Figure()
    # band
    fig.add_trace(go.Scatter(x=fm.ds, y=fm[f"{p}P90"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fm.ds, y=fm[f"{p}P10"], line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(139,92,246,0.22)", name="P10–P90 range", hoverinfo="skip"))
    hcol = "Rev_Unconstrained" if revenue else "Unconstrained"
    fig.add_trace(go.Scatter(x=hm.ds, y=hm[hcol], name="History · unconstrained demand",
                             line=dict(color=CYAN, width=2.4),
                             hovertemplate="%{x|%b %Y}<br>%{y:,.0f}<extra>Unconstrained</extra>"))
    if show_shipped:
        scol = "Rev_Shipped" if revenue else "Shipped"
        fig.add_trace(go.Scatter(x=hm.ds, y=hm[scol], name="History · shipped", line=dict(color=MUTED, width=1.3, dash="dot"),
                                 hovertemplate="%{x|%b %Y}<br>%{y:,.0f}<extra>Shipped</extra>"))
    # bridge the last history point into the forecast so the line is continuous
    if len(hm) and len(fm):
        bx = [hm.ds.iloc[-1]] + list(fm.ds)
        by = [hm[hcol].iloc[-1]] + list(fm[f"{p}P50"])
    else:
        bx, by = fm.ds, fm[f"{p}P50"]
    fig.add_trace(go.Scatter(x=bx, y=by, name="Forecast · P50", line=dict(color=VIOLET, width=3),
                             hovertemplate="%{x|%b %Y}<br>%{y:,.0f}<extra>P50</extra>"))
    mark_forecast(fig)
    fig.update_layout(height=height, hovermode="x unified", title=title,
                      yaxis_title="Revenue (USD)" if revenue else "Units",
                      yaxis_tickprefix="$" if revenue else "")
    return fig


# ----------------------------------------------------------------------------- layout safety net
def _tidy(fig):
    """Give every chart room for its title, legend and the HISTORY/FORECAST labels, so nothing overlaps.
    Title sits top-left, the legend is a row between title and plot, labels inside the plot are kept clear."""
    lay = fig.layout
    has_title = bool(lay.title and lay.title.text)
    legend_top = (lay.legend.y is None or lay.legend.y >= 1) and lay.legend.orientation in (None, "h")
    multi = sum(1 for t in fig.data if getattr(t, "showlegend", True) is not False and t.type != "pie") > 1
    show_legend = lay.showlegend is not False and (multi or lay.showlegend)
    top = 18
    if has_title:
        top += 38
        fig.update_layout(title=dict(x=0, xanchor="left", y=0.985, yanchor="top", yref="container", pad=dict(t=2)))
    if legend_top and show_legend:
        top += 52
        fig.update_layout(legend=dict(orientation="h", x=0, xanchor="left", y=1.0, yanchor="bottom", yref="paper",
                                      font=dict(size=11), tracegroupgap=2))
    m = lay.margin
    fig.update_layout(margin=dict(l=m.l if m.l is not None else 10, r=m.r if m.r is not None else 10,
                                  t=max(top, m.t or 0) if (has_title or (legend_top and show_legend)) else (m.t or 20),
                                  b=m.b if m.b is not None else 10))
    return fig


def _install_patch():
    """Wrap plotly_chart so every chart goes through _tidy. Streamlit binds `st.plotly_chart` to the main
    container at import time, so both the class method (used by columns/tabs) and `st.plotly_chart` are patched."""
    from streamlit.delta_generator import DeltaGenerator
    orig = getattr(DeltaGenerator.plotly_chart, "_orig", DeltaGenerator.plotly_chart)

    def plotly_chart(self, figure_or_data, *a, **kw):
        if hasattr(figure_or_data, "update_layout"):
            _tidy(figure_or_data)
            cfg = dict(kw.pop("config", None) or {})
            cfg.setdefault("displayModeBar", False)          # the toolbar sat on top of legends
            cfg.setdefault("displaylogo", False)
            kw["config"] = cfg
        return orig(self, figure_or_data, *a, **kw)

    plotly_chart._orig = orig
    DeltaGenerator.plotly_chart = plotly_chart
    st.plotly_chart = lambda *a, **kw: plotly_chart(st._main, *a, **kw)


_install_patch()
