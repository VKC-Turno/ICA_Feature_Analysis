from pathlib import Path

from functools import reduce
from copy import deepcopy
import re
import time
from io import BytesIO
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots

PAPER_BG = "rgba(255,255,255,0)"
PLOT_BG = "rgba(255,255,255,0)"
_base_template = pio.templates["plotly_white"]
_ica_template = deepcopy(_base_template)
_ica_template.layout.coloraxis.colorbar.bgcolor = PAPER_BG
_ica_template.layout.coloraxis.colorbar.bordercolor = "rgba(0,0,0,0)"
_ica_template.layout.coloraxis.colorbar.borderwidth = 0
_ica_template.layout.coloraxis.colorbar.tickcolor = "#1b1b1b"
_ica_template.layout.coloraxis.colorbar.tickfont = dict(color="#1b1b1b")
_ica_template.layout.coloraxis.colorbar.title = dict(font=dict(color="#1b1b1b"))
_ica_template.layout.hoverlabel = dict(
    bgcolor="rgba(255,255,255,0.98)",
    bordercolor="rgba(0,0,0,0.35)",
    font=dict(color="#000", size=15),
)
pio.templates["ica_theme"] = _ica_template
pio.templates.default = "ica_theme"

# Force hover label text color/size across all traces
PLOT_HOVER_TEMPLATE = "<b>%{fullData.name}</b><br>x: %{x}<br>y: %{y}<extra></extra>"


def set_black_text(fig: go.Figure) -> go.Figure:
    fig.update_layout(title_font_color="black", font_color="black", title_x=0.4)
    fig.update_traces(
        hovertemplate=PLOT_HOVER_TEMPLATE,
        hoverlabel=dict(
            font=dict(color="#000", size=15),
            bgcolor="rgba(255,255,255,0.98)",
            bordercolor="rgba(0,0,0,0.35)",
        ),
    )
    return fig


def pill(label: str, value: str) -> str:
    return f"<div class='pill'><span class='pill-label'>{label}:</span><span class='pill-value'>{value}</span></div>"


def register_plot(fig: go.Figure) -> None:
    """Store figures for optional export."""
    st.session_state.setdefault("plot_registry", []).append(fig)

def unique_key(base: str) -> str:
    st.session_state.setdefault("_key_counts", {})
    count = st.session_state["_key_counts"].get(base, 0)
    st.session_state["_key_counts"][base] = count + 1
    return f"{base}_{count}"
try:
    from scipy.signal import find_peaks, savgol_filter

    HAVE_SG = True
except Exception:  # pragma: no cover - optional
    HAVE_SG = False
    find_peaks = None  # type: ignore

V_STEP_DEFAULT = 0.005
SG_WINDOW_DEFAULT = 11
SG_POLY_DEFAULT = 3
MIN_V_SPAN_DEFAULT = 0.10


def ensure_odd(n: int) -> int:
    n = max(1, int(n))
    return n if n % 2 == 1 else n + 1


def parse_drop_cycles(text: str, allow_ranges: bool = False) -> set[int]:
    """
    Parse comma/space separated cycles. If allow_ranges, entries like '5-10' expand inclusively.
    Invalid tokens are ignored.
    """
    tokens = [t.strip() for t in text.replace(",", " ").split() if t.strip()]
    out: set[int] = set()
    for tok in tokens:
        if allow_ranges and "-" in tok:
            try:
                a, b = tok.split("-", 1)
                start, end = int(a), int(b)
                if start > end:
                    start, end = end, start
                out.update(range(start, end + 1))
                continue
            except ValueError:
                pass
        try:
            out.add(int(tok))
        except ValueError:
            continue
    return out


def compute_ica_savgol_for_cycle(
    df_cycle: pd.DataFrame,
    v_step: float = V_STEP_DEFAULT,
    sg_window: int = SG_WINDOW_DEFAULT,
    sg_poly: int = SG_POLY_DEFAULT,
    min_v_span: float = MIN_V_SPAN_DEFAULT,
    use_savgol: bool = True,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Compute (V_grid, dQ/dV) for one cycle:
      - sort by V, drop NaNs/duplicates
      - interpolate Q to a uniform V grid (v_step)
      - Savitzky–Golay derivative on Q(V) -> dQ/dV
    Returns (Vg, dQdVg) or None if not enough data.
    """
    v = pd.to_numeric(df_cycle["__volt__"], errors="coerce").to_numpy()
    q = pd.to_numeric(df_cycle["Capacity(Ah)"], errors="coerce").to_numpy()
    m = np.isfinite(v) & np.isfinite(q)
    v, q = v[m], q[m]
    if v.size < 3:
        return None

    o = np.argsort(v)
    v, q = v[o], q[o]

    dv = np.diff(v, prepend=np.nan)
    keep = ~np.isclose(dv, 0.0, atol=1e-9)
    v, q = v[keep], q[keep]
    if v.size < 3:
        return None

    if (v.max() - v.min()) < min_v_span:
        return None

    Vg = np.arange(v.min(), v.max() + v_step / 2, v_step)
    if Vg.size < max(7, sg_poly + 2):
        return None

    Qg = np.interp(Vg, v, q)

    if HAVE_SG and use_savgol:
        w = ensure_odd(max(sg_window, sg_poly + 2))
        if w > Vg.size:
            w = ensure_odd(max(sg_poly + 2, Vg.size - (1 - Vg.size % 2)))
            if w < sg_poly + 2:
                return None
        dQdV = savgol_filter(
            Qg, window_length=w, polyorder=sg_poly, deriv=1, delta=v_step, mode="interp"
        )
    else:
        Qs = pd.Series(Qg).rolling(ensure_odd(7), center=True, min_periods=1).mean().to_numpy()
        dQ = np.gradient(Qs)
        dV = np.gradient(Vg)
        with np.errstate(divide="ignore", invalid="ignore"):
            dQdV = dQ / dV

    ok = np.isfinite(Vg) & np.isfinite(dQdV)
    if ok.sum() < max(5, sg_poly + 2):
        return None
    return Vg[ok], dQdV[ok]


def compute_all_cycles(
    df: pd.DataFrame,
    cycle_col: str,
    v_step: float,
    sg_window: int,
    sg_poly: int,
    min_v_span: float,
    v_min: float,
    v_max: float,
    drop_cycles: set[int] | None,
    peak_prom: float | None,
    use_savgol: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    result = []
    peak_rows = []
    for cycle_value, sub in df.groupby(cycle_col):
        if drop_cycles and cycle_value in drop_cycles:
            continue
        filtered = sub.loc[(sub["__volt__"] >= v_min) & (sub["__volt__"] <= v_max)]
        out = compute_ica_savgol_for_cycle(
            filtered,
            v_step=v_step,
            sg_window=sg_window,
            sg_poly=sg_poly,
            min_v_span=min_v_span,
            use_savgol=use_savgol,
        )
        if out is None:
            continue
        Vg, dQdVg = out
        result.append(pd.DataFrame({cycle_col: cycle_value, "Voltage": Vg, "dQdV": dQdVg}))

        if HAVE_SG and peak_prom is not None and peak_prom >= 0:
            peak_idx, _ = find_peaks(np.abs(dQdVg), prominence=peak_prom)
            if peak_idx.size:
                peak_rows.append(
                    pd.DataFrame(
                        {
                            cycle_col: cycle_value,
                            "Voltage": Vg[peak_idx],
                            "dQdV": dQdVg[peak_idx],
                            "abs_dQdV": np.abs(dQdVg[peak_idx]),
                        }
                    )
                )

    agg = pd.concat(result, ignore_index=True) if result else pd.DataFrame(columns=[cycle_col, "Voltage", "dQdV"])
    peaks = (
        pd.concat(peak_rows, ignore_index=True)
        if peak_rows
        else pd.DataFrame(columns=[cycle_col, "Voltage", "dQdV", "abs_dQdV"])
    )
    return agg, peaks


def main() -> None:
    if "hc1_table" not in st.session_state:
        st.session_state["hc1_table"] = pd.DataFrame(columns=["Region", "(max |Capacity| vs AUC)"])
    if "summary_auc_df" not in st.session_state:
        st.session_state["summary_auc_df"] = pd.DataFrame()
    # reset plot registry each run to avoid duplicates across reruns
    st.session_state["plot_registry"] = []
    st.session_state["dsoc_figs_by_dod"] = {}
    st.set_page_config(page_title="dSOC/dV Explorer", layout="wide")
    st.markdown("<h1 style='text-align: center;'>ICA - feature Engineering (dSOC/dV)</h1>", unsafe_allow_html=True)

    st.markdown(
        """
        <style>
        :root {
            --text-dark: #1b1b1b;
            --metric-bg: rgba(255, 255, 255, 0.55);
            --metric-border: rgba(0, 0, 0, 0.08);
        }
        [data-testid="stAppViewContainer"] {
            background: #ffffff;
        }
        [data-testid="stSidebar"] {
            background: #ffffff !important;
        }
        [data-testid="stHeader"],
        [data-testid="stToolbar"] {
            background: transparent;
        }
        .stButton>button, .stDownloadButton>button, .stFormSubmitButton>button {
            background: rgba(255, 255, 255, 0.65);
            border: 1px solid rgba(0, 0, 0, 0.12);
            color: var(--text-dark);
            border-radius: 10px;
            padding: 0.45rem 0.9rem;
            font-weight: 600;
            transition: all 0.15s ease;
        }
        .stButton>button:hover, .stDownloadButton>button:hover, .stFormSubmitButton>button:hover {
            background: rgba(255, 255, 255, 0.8);
            border-color: rgba(0, 0, 0, 0.2);
        }
        [data-testid="stSelectbox"] > div {
            background: rgba(255, 255, 255, 0.65);
            border: 1px solid rgba(0, 0, 0, 0.12);
            border-radius: 10px;
        }
        [data-testid="stSelectbox"] svg {
            color: var(--text-dark);
        }
        /* Accents blended with the background gradient */
        .stSlider [data-testid="stSliderThumb"] {
            background-color: #c7c8f1 !important;
            border-color: #b9bce8 !important;
        }
        .stSlider [data-testid="stSliderTrack"] {
            color: #c7c8f1 !important;
        }
        .stSlider [data-testid="stSliderBar"] {
            background-color: #c7c8f1 !important;
        }
        [data-testid="stCheckbox"] input[type="checkbox"] {
            accent-color: #c7c8f1 !important;
        }
        [data-testid="stCheckbox"] input:checked + div {
            background-color: #c7c8f1 !important;
            border-color: #b9bce8 !important;
        }
        [data-testid="stRadio"] input[type="radio"] {
            accent-color: #c7c8f1 !important;
        }
        [data-testid="stRadio"] input:checked + div {
            border-color: #b9bce8 !important;
        }
        [data-testid="stRadio"] input:checked + div::after {
            background-color: #c7c8f1 !important;
        }
        input:focus, select:focus, textarea:focus {
            outline: none !important;
            box-shadow: 0 0 0 2px rgba(199, 200, 241, 0.45) !important;
            border-color: #b9bce8 !important;
        }
        [data-testid="stTextInput"] > div > div > input,
        [data-testid="stNumberInput"] > div > div > input,
        [data-testid="stTextArea"] textarea {
            background: rgba(255, 255, 255, 0.65);
            border: 1px solid rgba(0, 0, 0, 0.12);
            border-radius: 10px;
            color: var(--text-dark);
        }
        [data-testid="stNumberInput"] input[type="number"],
        [data-testid="stNumberInput"] input {
            background: rgba(255, 255, 255, 0.65) !important;
            color: var(--text-dark) !important;
        }
        [data-testid="stNumberInput"] button {
            background: rgba(255, 255, 255, 0.65) !important;
            border: 1px solid rgba(0, 0, 0, 0.12) !important;
            color: var(--text-dark) !important;
        }
        [data-testid="stNumberInput"] svg {
            color: var(--text-dark) !important;
            fill: var(--text-dark) !important;
        }
        [data-testid="stMultiSelect"] > div {
            background: rgba(255, 255, 255, 0.65);
            border: 1px solid rgba(0, 0, 0, 0.12);
            border-radius: 10px;
        }
        [data-testid="stCheckbox"] label {
            color: var(--text-dark) !important;
            font-weight: 600;
            letter-spacing: 0.2px;
        }
        .pill {
            background: rgba(255, 255, 255, 0.65);
            border: 1px solid rgba(0, 0, 0, 0.12);
            border-radius: 10px;
            padding: 5px 8px;
            display: inline-flex;
            gap: 6px;
            align-items: baseline;
            font-size: 0.82rem;
            color: #1b1b1b;
            box-shadow: 0 1px 6px rgba(0, 0, 0, 0.05);
            white-space: nowrap;
            margin: 4px auto;
        }
        .pill-label {
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.3px;
            font-size: 0.7rem;
        }
        div[data-testid="column"]:has(.panel-marker) {
            border: 1px solid rgba(0, 0, 0, 0.12);
            border-radius: 14px;
            padding: 12px;
            background: rgba(255, 255, 255, 0.22);
        }
        h1, h2, h3, p, label, .stMarkdown, .stCaption {
            color: var(--text-dark) !important;
            letter-spacing: 0.2px;
        }
        h1 {
            font-weight: 700;
            margin-bottom: 0.3rem;
        }
        h3 {
            font-weight: 600;
            margin: 0.4rem 0 0.2rem 0;
        }
        [data-testid="stMetric"] {
            text-align: center;
            background: var(--metric-bg);
            border: 1px solid var(--metric-border);
            border-radius: 10px;
            padding: 6px 6px;
            box-shadow: 0 1px 6px rgba(0, 0, 0, 0.05);
        }
        [data-testid="stMetric"] > div {
            display: flex;
            flex-direction: row;
            align-items: baseline;
            justify-content: center;
            gap: 6px;
        }
        [data-testid="stMetricLabel"] {
            color: #1f1f1f !important;
            text-align: center;
            font-size: 0.9rem;
            letter-spacing: 0.3px;
            text-transform: uppercase;
            display: inline-flex;
            align-items: baseline;
            white-space: nowrap;
            margin: 0;
        }
        [data-testid="stMetricValue"] {
            color: #111 !important;
            font-size: 0.9rem;
            font-weight: 600;
            display: inline-block;
            margin: 0;
        }
        [data-testid="stMetricLabel"]::after {
            content: ":";
            display: inline;
            margin-left: 2px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    make_details_path = Path("/home/kcv/Desktop/ICA_Feature_Analysis/data/additional_summary/Make_details.csv")
    if make_details_path.exists():
        try:
            make_df = pd.read_csv(make_details_path)
            if "make" in make_df.columns:
                makes = make_df["make"].astype(str).tolist()
                st.sidebar.selectbox("Make details", options=makes, index=0, key="selected_make")
        except Exception:
            pass
    from tabs import data_summary, ica_dsocdv
    tab1, tab2 = st.tabs(["Data Summary", "ICA (dSOC/dV)"])
    with tab1:
        data_summary.render()
    with tab2:
        ica_dsocdv.render({
            "PAPER_BG": PAPER_BG,
            "PLOT_BG": PLOT_BG,
            "V_STEP_DEFAULT": V_STEP_DEFAULT,
            "SG_WINDOW_DEFAULT": SG_WINDOW_DEFAULT,
            "SG_POLY_DEFAULT": SG_POLY_DEFAULT,
            "MIN_V_SPAN_DEFAULT": MIN_V_SPAN_DEFAULT,
            "HAVE_SG": HAVE_SG,
            "set_black_text": set_black_text,
            "register_plot": register_plot,
        })
    st.markdown("---")
    if st.button("Save all plots to PDF", key="save_dsoc_plots_pdf"):
        figs_by_dod = st.session_state.get("dsoc_figs_by_dod", {})
        dods_order = st.session_state.get("dsoc_dods_order", [])
        if not figs_by_dod:
            st.info("No plots to save.")
        else:
            from matplotlib.backends.backend_pdf import PdfPages
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            import numpy as np
            import matplotlib.pyplot as plt

            def fig_to_img(fig):
                canvas = FigureCanvasAgg(fig)
                canvas.draw()
                buf = np.asarray(canvas.buffer_rgba())
                return buf

            save_dir = Path("/home/kcv/Desktop/ICA_Feature_Analysis/output/plots")
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / "dsoc_dv_analysis.pdf"
            try:
                with PdfPages(save_path) as pdf:
                    # Build a single page preserving the on-screen grid
                    cols = len(dods_order) if dods_order else len(figs_by_dod)
                    dods = dods_order if dods_order else list(figs_by_dod.keys())
                    rows = max(len(figs_by_dod.get(d, [])) for d in dods)
                    fig_grid, axes = plt.subplots(
                        rows,
                        cols,
                        figsize=(cols * 4.2, rows * 3.2),
                        constrained_layout=True,
                    )
                    if rows == 1 and cols == 1:
                        axes = [[axes]]
                    elif rows == 1:
                        axes = [axes]
                    elif cols == 1:
                        axes = [[ax] for ax in axes]
                    for c, d in enumerate(dods):
                        figs = figs_by_dod.get(d, [])
                        for r in range(rows):
                            ax = axes[r][c]
                            ax.axis("off")
                            if r < len(figs):
                                img = fig_to_img(figs[r])
                                ax.imshow(img)
                    pdf.savefig(fig_grid)
                    plt.close(fig_grid)
                st.success(f"Saved PDF to {save_path}")
            except Exception as exc:
                st.error(f"Could not save PDF: {exc}")
if __name__ == "__main__":
    main()
