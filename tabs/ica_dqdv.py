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


@st.cache_data(show_spinner=False)
def _read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def _norm_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).strip().lower())


def _ensure_ica_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize common raw/exported column names to the internal names used by ICA.
    """
    out = df.copy()
    norm_to_cols: dict[str, list[str]] = {}
    for col in out.columns:
        norm_to_cols.setdefault(_norm_col(col), []).append(col)

    def _pick(candidates: list[str]) -> str | None:
        for cand in candidates:
            cols = norm_to_cols.get(cand)
            if cols:
                return cols[0]
        return None

    if "__volt__" not in out.columns:
        src = _pick(["volt", "voltv", "voltage", "voltagev", "cellvoltage"])
        if src:
            out["__volt__"] = pd.to_numeric(out[src], errors="coerce")

    if "Capacity(Ah)" not in out.columns:
        src = _pick(["capacityah", "capacity", "chargecapacityah"])
        if src:
            out["Capacity(Ah)"] = pd.to_numeric(out[src], errors="coerce")

    if "cont_cycle" not in out.columns:
        src = _pick(["contcycle", "cycleno", "cycle", "cyclenumber"])
        if src:
            out["cont_cycle"] = pd.to_numeric(out[src], errors="coerce")

    return out


@st.cache_data(show_spinner=False)
def _list_csv_files(data_dir: str) -> list[str]:
    return [str(p) for p in sorted(Path(data_dir).glob("*.csv"))]


def render(ctx: dict) -> None:
    PAPER_BG = ctx["PAPER_BG"]
    PLOT_BG = ctx["PLOT_BG"]
    V_STEP_DEFAULT = ctx["V_STEP_DEFAULT"]
    SG_WINDOW_DEFAULT = ctx["SG_WINDOW_DEFAULT"]
    SG_POLY_DEFAULT = ctx["SG_POLY_DEFAULT"]
    MIN_V_SPAN_DEFAULT = ctx["MIN_V_SPAN_DEFAULT"]
    HAVE_SG = ctx["HAVE_SG"]
    set_black_text = ctx["set_black_text"]
    register_plot = ctx["register_plot"]
    pill = ctx["pill"]
    unique_key = ctx["unique_key"]
    parse_drop_cycles = ctx["parse_drop_cycles"]
    compute_all_cycles = ctx["compute_all_cycles"]

    # Sidebar logo
    sidebar_logo = Path("/home/kcv/Desktop/ICA_CALB/turno_volt.png")
    if sidebar_logo.exists():
        st.sidebar.image(str(sidebar_logo), use_container_width=True)
    if not HAVE_SG:
        st.warning("SciPy not installed; using fallback gradient smoothing. Install scipy for Savitzky–Golay.")

    make_details_path = Path("/home/kcv/Desktop/ICA_Feature_Analysis/data/additional_summary/Make_details.csv")
    make_details_df = pd.DataFrame()
    if make_details_path.exists():
        try:
            make_details_df = _read_csv(str(make_details_path))
        except Exception:
            make_details_df = pd.DataFrame()

    features_dir = Path("/home/kcv/Desktop/ICA_CALB/features")
    corr_results_dir = Path("/home/kcv/Desktop/ICA_CALB/corr_results")
    plots_dir = Path("/home/kcv/Desktop/ICA_CALB/plots")

    if not make_details_df.empty and "make" in make_details_df.columns:
        make_options = make_details_df["make"].astype(str).tolist()
        selected_make = st.sidebar.selectbox("Make details", options=make_options, index=0, key="make_select_ica")
        make_row = make_details_df[make_details_df["make"].astype(str) == str(selected_make)]
        if not make_row.empty:
            row = make_row.iloc[0]
            data_dir = Path(str(row.get("data", "")))
            summary_path = Path(str(row.get("Summary_sheet", "")))
            kde_path = Path(str(row.get("kde_peaks_dod", "")))
            if "features" in make_details_df.columns and str(row.get("features", "")).strip():
                features_dir = Path(str(row.get("features", "")))
            if "corr_results" in make_details_df.columns and str(row.get("corr_results", "")).strip():
                corr_results_dir = Path(str(row.get("corr_results", "")))
            else:
                corr_results_dir = features_dir / "corr_results"
            if "plots" in make_details_df.columns and str(row.get("plots", "")).strip():
                plots_dir = Path(str(row.get("plots", "")))
            else:
                plots_dir = features_dir / "plots"
        else:
            data_dir = Path("/home/kcv/Desktop/ICA_Feature_Analysis/data/REPT/post_processed")
            summary_path = Path("/home/kcv/Desktop/ICA_Feature_Analysis/data/additional_summary/Longterm_Testing_Summary_REPT.csv")
            kde_path = Path("/home/kcv/Desktop/ICA_Feature_Analysis/data/additional_summary/kde_peaks_by_dod_REPT.csv")
            features_dir = Path("/home/kcv/Desktop/ICA_Feature_Analysis/features")
            corr_results_dir = features_dir / "corr_results"
            plots_dir = features_dir / "plots"
    else:
        data_dir = Path("/home/kcv/Desktop/ICA_Feature_Analysis/data/REPT/post_processed")
        summary_path = Path("/home/kcv/Desktop/ICA_Feature_Analysis/data/additional_summary/Longterm_Testing_Summary_REPT.csv")
        kde_path = Path("/home/kcv/Desktop/ICA_Feature_Analysis/data/additional_summary/kde_peaks_by_dod_REPT.csv")
        features_dir = Path("/home/kcv/Desktop/ICA_Feature_Analysis/features")
        corr_results_dir = features_dir / "corr_results"
        plots_dir = features_dir / "plots"
    csv_files = [Path(p) for p in _list_csv_files(str(data_dir))]
    if not csv_files:
        st.error(f"No CSV files found in {data_dir}")
        return

    def extract_cell_id(name: str) -> str | None:
        parts = name.split("_")
        if len(parts) >= 2 and parts[-2].isdigit() and len(parts[-2]) == 4:
            return parts[-2]
        match = re.search(r"(?:^|_)(\d{4})(?:_|$)", name)
        if match:
            return match.group(1)
        return None

    file_meta = []
    if summary_path.exists():
        summary_df = _read_csv(str(summary_path))
        summary_df["cell_name"] = summary_df["cell_name"].astype(str).str.zfill(4)
        cell_to_dod = dict(zip(summary_df["cell_name"], summary_df["dod"]))

        for p in csv_files:
            cell_id = extract_cell_id(p.stem)
            dod = cell_to_dod.get(cell_id) if cell_id else None
            file_meta.append({"name": p.name, "path": p, "cell_id": cell_id, "dod": dod})
    else:
        st.warning(f"Summary file not found: {summary_path}. Showing all files.")
        file_meta = [{"name": p.name, "path": p, "cell_id": None, "dod": None} for p in csv_files]

    file_meta_df = pd.DataFrame(file_meta)
    dod_options = ["All"]
    if "dod" in file_meta_df.columns:
        dod_values = sorted([d for d in file_meta_df["dod"].dropna().unique()])
        dod_options.extend(dod_values)

    st.markdown("---")
    cont_data, cont_kde, cont_summary = st.columns([1.3, 1.0, 2.2])
    with cont_data:
        st.markdown("<div class='panel-marker'></div>", unsafe_allow_html=True)
        st.markdown("**Data**")
        selected_dod = st.selectbox("Select DoD", options=dod_options, index=0, key="dod_select")
        if selected_dod != "All":
            filtered_df = file_meta_df[file_meta_df["dod"] == selected_dod]
        else:
            filtered_df = file_meta_df

        file_names = filtered_df["name"].tolist()
        if not file_names:
            st.warning("No files match the selected DoD.")
            return

        selected_name = st.selectbox("Select data file", options=file_names, index=0, key="file_select")

    with cont_kde:
        st.markdown("<div class='panel-marker'></div>", unsafe_allow_html=True)
        st.markdown("**KDE metrics**")
        kde_max_placeholder = st.empty()
        kde_min_placeholder = st.empty()
        kde_max_placeholder.markdown(pill("maxV_kde_peak", "—"), unsafe_allow_html=True)
        kde_min_placeholder.markdown(pill("minV_kde_peak", "—"), unsafe_allow_html=True)

    with cont_summary:
        st.markdown("<div class='panel-marker'></div>", unsafe_allow_html=True)
        st.markdown("**Cell summary**")
        row1 = st.columns(3)
        row2 = st.columns(3)
        row3 = st.columns(3)
        c_rate_placeholder = row1[0].empty()
        d_rate_placeholder = row1[1].empty()
        max_cont_placeholder = row1[2].empty()
        init_cap_placeholder = row2[0].empty()
        final_cap_placeholder = row2[1].empty()
        init_soh_placeholder = row2[2].empty()
        final_soh_placeholder = row3[0].empty()
        row3[1].markdown("&nbsp;", unsafe_allow_html=True)
        row3[2].markdown("&nbsp;", unsafe_allow_html=True)

        c_rate_placeholder.markdown(pill("c_rate", "—"), unsafe_allow_html=True)
        d_rate_placeholder.markdown(pill("d_rate", "—"), unsafe_allow_html=True)
        max_cont_placeholder.markdown(pill("max_cont_cycle", "—"), unsafe_allow_html=True)
        init_cap_placeholder.markdown(pill("initial_cap_charge_Ah", "—"), unsafe_allow_html=True)
        final_cap_placeholder.markdown(pill("final_capacity_charge_Ah", "—"), unsafe_allow_html=True)
        init_soh_placeholder.markdown(pill("Initial SoH", "—"), unsafe_allow_html=True)
        final_soh_placeholder.markdown(pill("Final SoH", "—"), unsafe_allow_html=True)
    selected_path = data_dir / selected_name
    # Show summary details for selected cell
    summary_record = None
    min_peak = None
    max_peak = None
    if summary_path.exists():
        cell_id = extract_cell_id(selected_path.stem)
        if cell_id:
            summary_row = summary_df[summary_df["cell_name"] == cell_id]
            if not summary_row.empty:
                summary_record = summary_row.iloc[0]
                st.session_state["current_cell_id"] = str(summary_record["cell_name"]).zfill(4)
                c_rate_placeholder.markdown(pill("c_rate", f"{summary_record['c_rate']}"), unsafe_allow_html=True)
                d_rate_placeholder.markdown(pill("d_rate", f"{summary_record['d_rate']}"), unsafe_allow_html=True)
                max_cont_placeholder.markdown(pill("max_cont_cycle", f"{summary_record['max_cont_cycle']}"), unsafe_allow_html=True)
                init_cap_placeholder.markdown(pill("initial_cap_charge_Ah", f"{summary_record['initial_cap_charge_Ah']}"), unsafe_allow_html=True)
                final_cap_placeholder.markdown(pill("final_capacity_charge_Ah", f"{summary_record['final_capacity_charge_Ah']}"), unsafe_allow_html=True)
                init_soh_placeholder.markdown(pill("Initial SoH", f"{summary_record['Initial SoH']}"), unsafe_allow_html=True)
                final_soh_placeholder.markdown(pill("Final SoH", f"{summary_record['Final SoH']}"), unsafe_allow_html=True)
                dod_value = summary_record["dod"]

                if kde_path.exists():
                    kde_df = pd.read_csv(kde_path)
                    kde_match = kde_df[kde_df["dod"].astype(str) == str(dod_value)]
                    if not kde_match.empty:
                        min_peak = float(kde_match.iloc[0]["minV_kde_peak"])
                        max_peak = float(kde_match.iloc[0]["maxV_kde_peak"])
                        kde_max_placeholder.markdown(pill("maxV_kde_peak", f"{max_peak:.4f} V"), unsafe_allow_html=True)
                        kde_min_placeholder.markdown(pill("minV_kde_peak", f"{min_peak:.4f} V"), unsafe_allow_html=True)
                        if st.session_state.get("selected_file_name") != selected_name:
                            st.session_state["selected_file_name"] = selected_name
                            st.session_state["v_min"] = min_peak
                            st.session_state["v_max"] = max_peak
                            v_step_from_kde = max((max_peak - min_peak) / 1000, 1e-6)
                            st.session_state["v_step"] = round(v_step_from_kde, 6)
                    else:
                        st.warning(f"No KDE peaks found for DoD {dod_value}.")
                else:
                    st.warning(f"KDE peaks file not found: {kde_path}")
            else:
                st.warning(f"No summary row found for cell_id {cell_id}.")
        else:
            st.warning("Could not extract cell_id from selected filename.")

    params_path = Path("/home/kcv/Desktop/ICA_CALB/ICA_parms_all_cells.csv")
    params_defaults: dict[str, float | int] = {}
    if params_path.exists():
        try:
            params_df = pd.read_csv(params_path)
            if not params_df.empty and "cell" in params_df.columns:
                cell_filter = st.session_state.get("current_cell_id")
                if cell_filter is not None:
                    match = params_df[
                        params_df["cell"].astype(str).str.zfill(4) == str(cell_filter).zfill(4)
                    ]
                    if not match.empty:
                        row = match.iloc[0]
                        params_defaults = {
                            "v_step": float(row.get("voltage_step", V_STEP_DEFAULT)),
                            "v_min": float(row.get("voltage_min", 3.2)),
                            "v_max": float(row.get("voltage_max", 3.3)),
                            "sg_window": int(row.get("sg_window", SG_WINDOW_DEFAULT)),
                            "sg_poly": int(row.get("sg_polyorder", SG_POLY_DEFAULT)),
                            "peak_prom": float(row.get("peak_prominence", 10.0)),
                            "drop_cycles": str(row.get("drop_cycles", "")),
                            "peak1_vmin": float(row.get("peak1_vmin", 0.0)),
                            "peak1_vmax": float(row.get("peak1_vmax", 0.0)),
                            "peak2_vmin": float(row.get("peak2_vmin", 0.0)),
                            "peak2_vmax": float(row.get("peak2_vmax", 0.0)),
                            "peak3_vmin": float(row.get("peak3_vmin", 0.0)),
                            "peak3_vmax": float(row.get("peak3_vmax", 0.0)),
                        }
        except Exception:
            params_defaults = {}
    # If we have per-cell params, apply them when the selected file changes
    if params_defaults and st.session_state.get("selected_params_cell") != st.session_state.get("current_cell_id"):
        st.session_state["selected_params_cell"] = st.session_state.get("current_cell_id")
        st.session_state["v_min"] = params_defaults.get("v_min", st.session_state.get("v_min", 3.2))
        st.session_state["v_max"] = params_defaults.get("v_max", st.session_state.get("v_max", 3.3))
        st.session_state["v_step"] = params_defaults.get("v_step", st.session_state.get("v_step", V_STEP_DEFAULT))
        st.session_state["drop_cycles_text"] = params_defaults.get("drop_cycles", "")

    with st.sidebar:
        st.header("Controls")
        dv_default = params_defaults.get("v_step", V_STEP_DEFAULT)
        window_default = params_defaults.get("sg_window", SG_WINDOW_DEFAULT)
        poly_default = params_defaults.get("sg_poly", SG_POLY_DEFAULT)
        peak_prom_default = params_defaults.get("peak_prom", 10.0)
        st.session_state.setdefault("v_step", dv_default)
        dv = st.number_input(
            "Voltage step (v_step)",
            min_value=1e-6,
            step=0.0005,
            format="%.6f",
            key="v_step",
        )
        st.session_state.setdefault("v_min", params_defaults.get("v_min", 3.2))
        st.session_state.setdefault("v_max", params_defaults.get("v_max", 3.3))
        v_min = st.number_input(
            "Voltage min",
            step=0.1,
            format="%.2f",
            key="v_min",
        )
        v_max = st.number_input(
            "Voltage max",
            step=0.1,
            format="%.2f",
            key="v_max",
        )
        use_sg = st.checkbox("Apply Sav-Gol", value=True)
        window = st.slider("SG window (odd)", min_value=3, max_value=101, value=window_default, step=2)
        poly = st.slider("SG poly order", min_value=2, max_value=5, value=poly_default, step=1)
        min_span = st.number_input("Min voltage span per cycle", min_value=0.0, value=MIN_V_SPAN_DEFAULT, step=0.01, format="%.3f")
        peak_prom = st.number_input("Peak prominence (|dQ/dV|)", min_value=0.0, value=peak_prom_default, step=5.0, format="%.1f")
        mark_peaks = st.checkbox("Mark peaks", value=True)
        drop_mode = "Comma-separated ranges"
        st.markdown("Drop cycles mode: Comma-separated ranges (e.g., 5-10, 12, 20-22)")
        st.session_state.setdefault("drop_cycles_text", params_defaults.get("drop_cycles", ""))
        drop_text = st.session_state["drop_cycles_text"].replace(";", ",")
        drop_cycle_text = st.text_input("Drop cycles", value=drop_text)
        drop_cycle_enabled = st.checkbox("Exclude these cycles", value=False)
        if not st.session_state.get("plot_every_initialized"):
            st.session_state["plot_every"] = 10
            st.session_state["plot_every_initialized"] = True
        plot_every = st.number_input("Plot every nth cycle", min_value=1, value=int(st.session_state["plot_every"]), step=1, key="plot_every")

        st.markdown("---")
        st.subheader("Save Parameters")
        save_params = st.button("Append to ICA_parms_all_cells.csv")
        if save_params:
            st.session_state["save_params_clicked"] = True

        if st.session_state.get("save_params_clicked"):
            params_path = Path("/home/kcv/Desktop/ICA_CALB/ICA_parms_all_cells.csv")
            current_cell = st.session_state.get("current_cell_id", "")
            if not current_cell:
                st.warning("No cell selected yet. Please select a data file first.")
            else:
                existing_df = pd.read_csv(params_path) if params_path.exists() else pd.DataFrame()
                exists = (
                    not existing_df.empty
                    and "cell" in existing_df.columns
                    and (existing_df["cell"].astype(str).str.zfill(4) == str(current_cell).zfill(4)).any()
                )

                if exists and not st.session_state.get("confirm_update", False):
                    st.warning(f"Cell {current_cell} already exists in the CSV.")
                    if st.button("Update existing row"):
                        st.session_state["confirm_update"] = True
                    if st.button("Cancel"):
                        st.session_state["save_params_clicked"] = False
                        st.session_state["confirm_update"] = False
                else:
                    summary_row = summary_df[summary_df["cell_name"] == current_cell]
                    c_rate_val = summary_row.iloc[0]["c_rate"] if not summary_row.empty else ""
                    d_rate_val = summary_row.iloc[0]["d_rate"] if not summary_row.empty else ""
                    dod_val = summary_row.iloc[0]["dod"] if not summary_row.empty else ""

                    payload = {
                        "cell": current_cell,
                        "drop_cycles": drop_cycle_text,
                        "c_rate": c_rate_val,
                        "d_rate": d_rate_val,
                        "dod": dod_val,
                        "voltage_step": st.session_state.get("v_step"),
                        "voltage_min": st.session_state.get("v_min"),
                        "voltage_max": st.session_state.get("v_max"),
                        "sg_window": window,
                        "sg_polyorder": poly,
                        "peak_prominence": peak_prom,
                        "peak1_vmin": st.session_state.get("vmin_1"),
                        "peak1_vmax": st.session_state.get("vmax_1"),
                        "peak2_vmin": st.session_state.get("vmin_2"),
                        "peak2_vmax": st.session_state.get("vmax_2"),
                        "peak3_vmin": st.session_state.get("vmin_3"),
                        "peak3_vmax": st.session_state.get("vmax_3"),
                    }

                    if existing_df.empty:
                        out_df = pd.DataFrame([payload])
                    else:
                        if exists:
                            out_df = existing_df.copy()
                            mask = out_df["cell"].astype(str).str.zfill(4) == str(current_cell).zfill(4)
                            for k, v in payload.items():
                                out_df.loc[mask, k] = v
                        else:
                            out_df = pd.concat([existing_df, pd.DataFrame([payload])], ignore_index=True)

                    out_df.to_csv(params_path, index=False)
                    st.success(f"Saved parameters for cell {current_cell} to {params_path}.")
                    st.session_state["save_params_clicked"] = False
                    st.session_state["confirm_update"] = False
    try:
        df = _read_csv(str(selected_path))
        df = _ensure_ica_columns(df)
    except Exception as exc:  # pragma: no cover - defensive
        st.error(f"Could not read file: {exc}")
        return

    # Fixed column names for this dataset to simplify the UI
    cycle_col = "cont_cycle"
    volt_col = "__volt__"
    cap_col = "Capacity(Ah)"

    missing_cols = [c for c in [cycle_col, volt_col, cap_col] if c not in df.columns]
    if missing_cols:
        st.error(
            "Missing required columns after normalization: "
            + ", ".join(missing_cols)
            + "."
        )
        return

    if dv <= 0 or v_max <= v_min:
        st.error("Voltage step must be > 0 and v_max must be greater than v_min.")
        return

    drop_value: set[int] | None = None
    if drop_cycle_enabled and drop_cycle_text.strip():
        allow_ranges = True
        parsed = parse_drop_cycles(drop_cycle_text, allow_ranges=allow_ranges)
        drop_value = parsed if parsed else None

    peak_arg = peak_prom if mark_peaks else None
    cap_df = df.copy()
    if drop_value:
        cap_df = cap_df[~cap_df[cycle_col].isin(drop_value)]
    plot_every = int(st.session_state.get("plot_every", 1))

    df_stats = df.copy()
    if drop_value:
        df_stats = df_stats[~df_stats[cycle_col].isin(drop_value)]
    if not df_stats.empty:
        v_stats = df_stats.groupby(cycle_col)[volt_col].agg(["max", "min"])
        avg_max_v = v_stats["max"].mean()
        avg_min_v = v_stats["min"].mean()
        min_cycle = int(df_stats[cycle_col].min())
        max_cycle = int(df_stats[cycle_col].max())
        total_cycles = df_stats[cycle_col].nunique()

        metrics = []
        metrics.extend(
            [
                ("Avg max voltage (per cycle)", f"{avg_max_v:.4f} V"),
                ("Avg min voltage (per cycle)", f"{avg_min_v:.4f} V"),
                ("Total cycles (after drop)", f"{total_cycles}"),
                ("Cycle range (from original data)", f"{min_cycle} to {max_cycle}"),
            ]
        )

        if metrics:
            st.markdown("---")
            st.markdown("<h3 style='text-align: center;'>Cycle Summary</h3>", unsafe_allow_html=True)
            cols = st.columns(len(metrics))
            for col, (label, value) in zip(cols, metrics):
                col.metric(label, value)

    plot_every = max(1, int(plot_every))
    plot_cycles_base = list(pd.unique(cap_df[cycle_col]))
    plot_cycles = plot_cycles_base[::plot_every] if plot_cycles_base else []
    plot_cycle_set = set(plot_cycles)

    cap_abs = (
        cap_df.assign(
            cap_abs=cap_df["Capacity(Ah)"].abs()
        )
        .groupby(cycle_col)["cap_abs"]
        .max()
        .reset_index()
    )
    cap_abs = cap_abs.assign(
        SoH=100.0 * cap_abs["cap_abs"] / 72.0,
    )
    initial_cap = cap_abs["cap_abs"].iloc[0] if not cap_abs.empty else 1.0
    cap_abs["Rel_SoH"] = cap_abs["cap_abs"] / initial_cap * 100.0
    cap_abs_plot = cap_abs[cap_abs[cycle_col].isin(plot_cycle_set)] if plot_cycle_set else cap_abs
    fig_cap = make_subplots(specs=[[{"secondary_y": True}]])
    fig_cap.add_trace(
        go.Scatter(
            x=cap_abs_plot[cycle_col],
            y=cap_abs_plot["cap_abs"],
            mode="lines+markers",
            name="Max |Capacity|",
            line=dict(color="green"),
            marker=dict(color="green"),
        ),
        secondary_y=False,
    )
    fig_cap.add_trace(
        go.Scatter(
            x=cap_abs_plot[cycle_col],
            y=cap_abs_plot["SoH"],
            mode="lines+markers",
            name="SoH",
            line=dict(color="green"),
            marker=dict(color="green"),
        ),
        secondary_y=True,
    )
    fig_cap.add_trace(
        go.Scatter(
            x=cap_abs_plot[cycle_col],
            y=cap_abs_plot["Rel_SoH"],
            mode="lines+markers",
            name="Rel SoH(%)",
            line=dict(color="green"),
            marker=dict(color="green"),
            yaxis="y3",
        )
    )
    fig_cap.update_layout(
        title="Capacity vs Cycle number (max |Capacity|) with SoH",
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color="black"),
        legend=dict(
            font=dict(color="black"),
            title_font=dict(color="black"),
            bgcolor="white",
            bordercolor="black",
            borderwidth=0,
            tracegroupgap=0,
        ),
        showlegend=False,
    )
    fig_cap.update_xaxes(
        title_text="Cycle number",
        tickfont=dict(color="black"),
        title_font=dict(color="black"),
        gridcolor="#e0e0e0",
        zerolinecolor="#cccccc",
    )
    fig_cap.update_yaxes(
        title_text="Max |Capacity| (Ah)",
        tickfont=dict(color="black", size=12),
        title_font=dict(color="black", size=12),
        gridcolor="#e0e0e0",
        zerolinecolor="#cccccc",
        secondary_y=False,
        showline=True,
        linecolor="black",
        tickcolor="black",
        color="black",
        mirror=True,
        showticklabels=True,
        automargin=True,
    )
    fig_cap.update_yaxes(
        title_text="Abs SoH(%)",
        tickfont=dict(color="black"),
        title_font=dict(color="black"),
        gridcolor="#e0e0e0",
        zerolinecolor="#cccccc",
        secondary_y=True,
        showline=True,
        linecolor="black",
        mirror=False,
    )
    fig_cap.update_layout(
        yaxis3=dict(
            title="Rel SoH(%)",
            tickfont=dict(color="red"),
            title_font=dict(color="red"),
            overlaying="y",
            side="right",
            position=1.0,
            showgrid=False,
            showline=True,
            linecolor="red",
            mirror=False,
            tickcolor="red",
        )
    )
    set_black_text(fig_cap)
    register_plot(fig_cap)
    first_row_figs: list = [fig_cap]

    # Voltage vs time colored by cycle
    time_col_candidates = ["__abs_dt__", "Absolute time"]
    time_col = next((c for c in time_col_candidates if c in df.columns), None)
    fig_v_time = None
    if time_col:
        time_df = cap_df.copy()
        if plot_cycle_set:
            time_df = time_df[time_df[cycle_col].isin(plot_cycle_set)]
        current_col_candidates = ["Current(A)", "__curr__", "current", "Current", "I"]
        current_col = next((c for c in current_col_candidates if c in time_df.columns), None)
        fig_v_time = make_subplots(specs=[[{"secondary_y": True}]])
        fig_v_time.add_trace(
            go.Scatter(
                x=time_df[time_col],
                y=time_df[volt_col],
                mode="markers",
                name="Voltage",
                marker=dict(color="blue", size=4, opacity=0.8),
            ),
            secondary_y=False,
        )
        if current_col:
            fig_v_time.add_trace(
                go.Scatter(
                    x=time_df[time_col],
                    y=time_df[current_col],
                    mode="markers",
                    name="Current",
                    marker=dict(color="red", size=4, opacity=0.8),
                ),
                secondary_y=True,
            )
        fig_v_time.update_layout(
            paper_bgcolor=PAPER_BG,
            plot_bgcolor=PLOT_BG,
            font=dict(color="black"),
            title="Voltage vs Time",
            legend=dict(font=dict(color="black"), title_font=dict(color="black"), bgcolor="white"),
        )
        fig_v_time.update_xaxes(
            title_text="Time",
            tickfont=dict(color="black"),
            title_font=dict(color="black"),
            gridcolor="#e0e0e0",
            zerolinecolor="#cccccc",
        )
        fig_v_time.update_yaxes(
            title_text="Voltage",
            tickfont=dict(color="black"),
            title_font=dict(color="black"),
            gridcolor="#e0e0e0",
            zerolinecolor="#cccccc",
            secondary_y=False,
        )
        fig_v_time.update_yaxes(
            title_text="Current" if current_col else "",
            tickfont=dict(color="red"),
            title_font=dict(color="red"),
            secondary_y=True,
            showgrid=False,
            showline=True,
            linecolor="red",
            tickcolor="red",
        )
        set_black_text(fig_v_time)
        first_row_figs.append(fig_v_time)
        register_plot(fig_v_time)

    cap_df_abs = (
        cap_df.assign(cap_abs=cap_df["Capacity(Ah)"].abs())
        .sort_values([cycle_col, "cap_abs"])
    )
    if plot_cycle_set:
        cap_df_abs = cap_df_abs[cap_df_abs[cycle_col].isin(plot_cycle_set)]
    fig_cap_volt = px.scatter(
        cap_df_abs,
        x=volt_col,
        y="cap_abs",
        color=cycle_col,
        color_continuous_scale="Viridis",
        labels={volt_col: "Voltage", "cap_abs": "|Capacity| (Ah)", cycle_col: "Cycle number"},
        title="Capacity vs Voltage (colored by cycle)",
        render_mode="svg",
    )
    fig_cap_volt.update_traces(mode="markers", marker=dict(size=3, opacity=0.8))
    fig_cap_volt.update_layout(
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color="black"),
        xaxis=dict(
            tickfont=dict(color="black"),
            title=dict(font=dict(color="black")),
            gridcolor="#e0e0e0",
            zerolinecolor="#cccccc",
        ),
        yaxis=dict(
            tickfont=dict(color="black"),
            title=dict(font=dict(color="black")),
            gridcolor="#e0e0e0",
            zerolinecolor="#cccccc",
        ),
        coloraxis_colorbar=dict(
            title=dict(text="Cycle number", font=dict(color="black")),
            tickfont=dict(color="black"),
            outlinecolor="rgba(0,0,0,0)",
            outlinewidth=0,
            bgcolor=PAPER_BG,
            bordercolor="rgba(0,0,0,0.12)",
        ),
    )
    set_black_text(fig_cap_volt)
    first_row_figs.append(fig_cap_volt)
    register_plot(fig_cap_volt)

    # display the first three plots in a 1x3 layout
    if first_row_figs:
        cols = st.columns(len(first_row_figs))
        for i, f in enumerate(first_row_figs):
            cols[i].plotly_chart(f, use_container_width=True)
    agg, peaks = compute_all_cycles(
        df,
        cycle_col=cycle_col,
        v_step=dv,
        sg_window=window,
        sg_poly=poly,
        min_v_span=min_span,
        v_min=v_min,
        v_max=v_max,
        drop_cycles=drop_value,
        peak_prom=peak_arg,
        use_savgol=use_sg,
    )
    if agg.empty:
        st.warning("No data in the selected voltage window after processing.")
        return

    left_cut = None
    right_cut = None
    regions = []
    region_map: dict[str, tuple[float, float]] = {}

    agg_cycle_vals = pd.to_numeric(agg[cycle_col], errors="coerce").dropna().to_numpy()
    agg_cycle_set = set(agg_cycle_vals.tolist())
    cycles_source = pd.to_numeric(cap_df[cycle_col], errors="coerce").dropna().unique()
    cycles = [c for c in cycles_source if c in agg_cycle_set]
    plot_cycles = cycles[::plot_every] if cycles else []
    plot_cycle_set = set(plot_cycles)
    plot_colors = sample_colorscale("Viridis", np.linspace(0, 1, len(plot_cycles))) if plot_cycles else []

    st.markdown("---")
    st.markdown(
        "<h2 style='text-align: center;'>Incremental Capacity Analysis</h2>",
        unsafe_allow_html=True,
    )

    fig = go.Figure()
    for cyc, color in zip(plot_cycles, plot_colors):
        sub = agg[agg[cycle_col] == cyc]
        fig.add_trace(
            go.Scatter(
                x=sub["Voltage"],
                y=sub["dQdV"],
                mode="lines",
                name=f"Cycle {cyc}",
                line=dict(color=color),
            )
        )
        if mark_peaks and not peaks.empty:
            sub_peaks = peaks[peaks[cycle_col] == cyc]
            if not sub_peaks.empty:
                fig.add_trace(
                    go.Scatter(
                        x=sub_peaks["Voltage"],
                        y=sub_peaks["dQdV"],
                        mode="markers",
                        marker=dict(color=color, size=8, symbol="x", line=dict(width=1, color="black")),
                        name=f"Peaks {cyc}",
                        showlegend=False,
                    )
                )

    if plot_cycles:
        cmin, cmax = min(plot_cycles), max(plot_cycles)
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(
                    colorscale="Viridis",
                    color=[cmin, cmax],
                    cmin=cmin,
                    cmax=cmax,
                    showscale=True,
                    colorbar=dict(
                        title=dict(text="Cycle number", font=dict(color="black")),
                        tickfont=dict(color="black"),
                        outlinecolor="rgba(0,0,0,0)",
                        outlinewidth=0,
                        bgcolor=PAPER_BG,
                        bordercolor="rgba(0,0,0,0.12)",
                    ),
                    size=0,
                ),
                hoverinfo="none",
                        showlegend=False,
                    )
                )

    # Shade three voltage regions: center as Peak 1, left as Peak 2, right as Peak 3
    if not peaks.empty:
        v_min_peaks = peaks["Voltage"].min()
        v_max_peaks = peaks["Voltage"].max()
        span = v_max_peaks - v_min_peaks
        eps = max(dv, 0.001)
        if span > 0:
            left_cut = v_min_peaks + span / 3
            right_cut = v_min_peaks + 2 * span / 3
        else:
            left_cut = v_min_peaks - eps
            right_cut = v_max_peaks + eps

        regions = [
            ("Peak 2 region", v_min_peaks - eps, left_cut, "rgba(0, 191, 255, 0.12)"),
            ("Peak 1 region", left_cut, right_cut, "rgba(255, 165, 0, 0.15)"),
            ("Peak 3 region", right_cut, v_max_peaks + eps, "rgba(144, 238, 144, 0.15)"),
        ]
        region_map = {name: (x0, x1) for name, x0, x1, _ in regions}
        for name, x0, x1, color in regions:
            if x1 <= x0:
                continue
            fig.add_vrect(
                x0=x0,
                x1=x1,
                fillcolor=color,
                opacity=0.9,
                line_width=0,
                annotation_text=name,
                annotation_position="top left",
                annotation_font=dict(color="black"),
            )

    fig.update_layout(
        title="dQ/dV Vs V",
        xaxis_title="Voltage",
        yaxis_title="dQ/dV",
        font=dict(color="black"),
        xaxis=dict(
            tickfont=dict(color="black"),
            title=dict(font=dict(color="black")),
            gridcolor="#e0e0e0",
            zerolinecolor="#cccccc",
        ),
        yaxis=dict(
            tickfont=dict(color="black"),
            title=dict(font=dict(color="black")),
            gridcolor="#e0e0e0",
            zerolinecolor="#cccccc",
        ),
        showlegend=False,
        legend=dict(
            font=dict(color="black"),
            title_font=dict(color="black"),
        ),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    set_black_text(fig)
    register_plot(fig)
    st.plotly_chart(fig, use_container_width=True)
    first_row_figs = [fig]

    st.markdown("---")
    st.markdown("<h3 style='text-align: center;'>Health Indicator 1: AUC</h3>", unsafe_allow_html=True)
    if regions:
        region_items = list(region_map.items())
        cols = st.columns(3)
        for idx, (region_name, (x0_r, x1_r)) in enumerate(region_items):
            col = cols[idx % 3]
            with col:
                region_num = {"Peak 1 region": "1", "Peak 2 region": "2", "Peak 3 region": "3"}.get(region_name, region_name)
                st.markdown(f"#### {region_name}")
                default_vmin = params_defaults.get(f"peak{region_num}_vmin", float(x0_r))
                default_vmax = params_defaults.get(f"peak{region_num}_vmax", float(x1_r))
                sub_v_min = st.number_input(
                    f"{region_name} Vmin",
                    value=float(default_vmin),
                    step=0.001,
                    format="%.4f",
                    key=f"vmin_{region_num}",
                )
                sub_v_max = st.number_input(
                    f"{region_name} Vmax",
                    value=float(default_vmax),
                    step=0.001,
                    format="%.4f",
                    key=f"vmax_{region_num}",
                )
                if sub_v_max <= sub_v_min:
                    st.warning("Max must be greater than min.")
                    continue
                agg_region = agg[(agg["Voltage"] >= sub_v_min) & (agg["Voltage"] <= sub_v_max)]
                if agg_region.empty:
                    st.info("No data in this subset.")
                    continue

                fig_region = go.Figure()
                for cyc, color in zip(plot_cycles, plot_colors):
                    sub = agg_region[agg_region[cycle_col] == cyc]
                    if sub.empty:
                        continue
                    fig_region.add_trace(
                        go.Scatter(
                            x=sub["Voltage"],
                            y=sub["dQdV"],
                            mode="lines",
                            name=f"Cycle {cyc}",
                            line=dict(color=color),
                            showlegend=False,
                        )
                    )
                # Overlay peaks within this region using same style as main ICA plot
                if not peaks.empty:
                    peaks_region = peaks[
                        (peaks["Voltage"] >= sub_v_min) & (peaks["Voltage"] <= sub_v_max)
                    ]
                    if plot_cycle_set:
                        peaks_region = peaks_region[peaks_region[cycle_col].isin(plot_cycle_set)]
                    if not peaks_region.empty:
                        for cyc, color in zip(plot_cycles, plot_colors):
                            sub_peaks = peaks_region[peaks_region[cycle_col] == cyc]
                            if sub_peaks.empty:
                                continue
                            fig_region.add_trace(
                                go.Scatter(
                                    x=sub_peaks["Voltage"],
                                    y=sub_peaks["dQdV"],
                                    mode="markers",
                                    marker=dict(color=color, size=8, symbol="x", line=dict(width=1, color="black")),
                                    name=f"Peaks {cyc}",
                                    showlegend=False,
                                )
                            )
                if plot_cycles:
                    cmin, cmax = min(plot_cycles), max(plot_cycles)
                    fig_region.add_trace(
                        go.Scatter(
                            x=[None],
                            y=[None],
                            mode="markers",
                            marker=dict(
                                colorscale="Viridis",
                                color=[cmin, cmax],
                                cmin=cmin,
                                cmax=cmax,
                                showscale=True,
                                colorbar=dict(
                                    title=dict(text="Cycle number", font=dict(color="black")),
                                    tickfont=dict(color="black"),
                                    outlinecolor="rgba(0,0,0,0)",
                                    outlinewidth=0,
                                    bgcolor=PAPER_BG,
                                ),
                                size=0,
                            ),
                            hoverinfo="none",
                            showlegend=False,
                        )
                    )
                fig_region.update_layout(
                    title=f"{region_name}: dQ/dV vs V",
                    paper_bgcolor=PAPER_BG,
                    plot_bgcolor=PLOT_BG,
                    font=dict(color="black"),
                    xaxis=dict(
                        tickfont=dict(color="black"),
                        title=dict(font=dict(color="black")),
                        gridcolor="#e0e0e0",
                        zerolinecolor="#cccccc",
                    ),
                    yaxis=dict(
                        tickfont=dict(color="black"),
                        title=dict(font=dict(color="black")),
                        gridcolor="#e0e0e0",
                        zerolinecolor="#cccccc",
                    ),
                )
                set_black_text(fig_region)
                st.plotly_chart(fig_region, use_container_width=True)
                register_plot(fig_region)

                auc_rows = []
                for cyc in cycles:
                    sub = agg_region[agg_region[cycle_col] == cyc].sort_values("Voltage")
                    if len(sub) >= 2:
                        auc = np.trapezoid(sub["dQdV"], sub["Voltage"])
                        auc_rows.append({"Cycle": cyc, "AUC": auc})
                if not auc_rows:
                    st.info("No AUC for this region.")
                    continue
                auc_df = (
                    pd.DataFrame(auc_rows)
                    .rename(columns={"Cycle": cycle_col, "AUC": f"AUC_{region_num}_{sub_v_min:.4f}_{sub_v_max:.4f}"})
                )
                auc_col = auc_df.columns[-1]
                auc_plot_df = auc_df[auc_df[cycle_col].isin(plot_cycle_set)] if plot_cycle_set else auc_df
                fig_auc = px.line(auc_plot_df, x=cycle_col, y=auc_col, markers=True, title=f"{region_name}: AUC vs Cycle")
                fig_auc.update_layout(
                    paper_bgcolor=PAPER_BG,
                    plot_bgcolor=PLOT_BG,
                    font=dict(color="black"),
                    xaxis=dict(
                        tickfont=dict(color="black"),
                        title=dict(font=dict(color="black")),
                        gridcolor="#e0e0e0",
                        zerolinecolor="#cccccc",
                    ),
                    yaxis=dict(
                        tickfont=dict(color="black"),
                        title=dict(font=dict(color="black")),
                        gridcolor="#e0e0e0",
                        zerolinecolor="#cccccc",
                    ),
                )
                fig_auc.update_traces(line=dict(color="black"))
                set_black_text(fig_auc)
                st.plotly_chart(fig_auc, use_container_width=True)
                register_plot(fig_auc)
                st.dataframe(auc_df, use_container_width=True)

                if st.button(f"Update AUC ({region_name})", key=f"update_auc_{region_num}_{idx}"):
                    stored_auc = st.session_state.get("summary_auc_df")
                    if stored_auc is None or stored_auc.empty:
                        st.session_state["summary_auc_df"] = auc_df.copy()
                    else:
                        merged_auc = stored_auc.copy()
                        if auc_col in merged_auc.columns:
                            merged_auc = merged_auc.drop(columns=[auc_col])
                        merged_auc = merged_auc.merge(auc_df, on=cycle_col, how="outer")
                        st.session_state["summary_auc_df"] = merged_auc
                    st.success(f"AUC table updated for {region_name}.")
                    st.rerun()

                cap_cycle_max = cap_abs.set_index(cycle_col)["cap_abs"]
                joined_auc = pd.concat(
                    [cap_cycle_max, auc_df.set_index(cycle_col)[auc_col]],
                    axis=1,
                    join="inner",
                ).dropna()
                corr_auc_val = None
                if len(joined_auc) >= 2:
                    corr_auc_val = joined_auc.corr().iloc[0, 1]
                    st.write(f"Correlation (max |Capacity| vs AUC): **{corr_auc_val:.4f}**")
                else:
                    st.write("Correlation (max |Capacity| vs AUC): not enough data.")
                if st.button(f"Update HC1 table ({region_name})", key=f"update_hc1_{region_num}_{idx}"):
                    new_row = {
                        "Region": region_name,
                        "(max |Capacity| vs AUC)": f"{corr_auc_val:.4f}" if corr_auc_val is not None else "N/A",
                    }
                    existing = st.session_state.get("hc1_table", pd.DataFrame(columns=["Region", "(max |Capacity| vs AUC)"]))
                    # drop any previous entry for this region, then append the new value
                    existing = existing[existing["Region"] != region_name]
                    st.session_state["hc1_table"] = pd.concat([existing, pd.DataFrame([new_row])], ignore_index=True)
                    st.success(f"HC1 table updated for {region_name}.")

    st.markdown("---")
    st.markdown("<h3 style='text-align: center;'>Health Indicator 2: Peak dQ/dV</h3>", unsafe_allow_html=True)
    peak_tables = []
    for name, (x0_r, x1_r) in region_map.items():
        reg = peaks[(peaks["Voltage"] >= x0_r) & (peaks["Voltage"] <= x1_r)]
        region_num = {"Peak 1 region": 1, "Peak 2 region": 2, "Peak 3 region": 3}.get(name, name)
        tbl = (
            reg.assign(abs_dQdV=np.abs(reg["dQdV"]))
            [[cycle_col, "abs_dQdV", "Voltage"]]
            .sort_values(cycle_col)
            .rename(
                columns={
                    "abs_dQdV": f"peak_abs_dQdV_{region_num}",
                    "Voltage": f"peak_voltage_{region_num}",
                }
            )
        )
        peak_tables.append(tbl)
    region_figs: list[go.Figure] = []
    if regions:
        region_items = list(regions)
        ncols = min(3, len(region_items))
        cols = st.columns(ncols)
        for idx, (region_name, x0_r, x1_r, _) in enumerate(region_items):
            col = cols[idx % ncols]
            with col:
                st.markdown(f"### {region_name}")
                peak_subset = peaks[(peaks["Voltage"] >= x0_r) & (peaks["Voltage"] <= x1_r)]
                if peak_subset.empty:
                    st.info(f"No peaks in {region_name}.")
                    continue
                # Correlation: per-cycle max |capacity| vs max |dQ/dV| in this region
                peak_cycle_max = (
                    peak_subset.assign(abs_dQdV=np.abs(peak_subset["dQdV"]))
                    .groupby(cycle_col)["abs_dQdV"]
                    .max()
                )
                peak_v_cycle_max = peak_subset.groupby(cycle_col)["Voltage"].max()
                cap_cycle_max = cap_abs.set_index(cycle_col)["cap_abs"]
                joined = (
                    pd.concat([cap_cycle_max, peak_cycle_max], axis=1, join="inner")
                    .dropna()
                )
                joined_v = pd.concat([cap_cycle_max, peak_v_cycle_max], axis=1, join="inner").dropna()
                if len(joined) >= 2:
                    corr_val = joined.corr().iloc[0, 1]
                    st.write(f"Correlation (max |Capacity| vs peak |dQ/dV| in {region_name}): **{corr_val:.4f}**")
                else:
                    st.write("Correlation (max |Capacity| vs peak |dQ/dV|): not enough data in this region.")
                if len(joined_v) >= 2:
                    corr_v = joined_v.corr().iloc[0, 1]
                    st.write(f"Correlation (max |Capacity| vs peak Voltage in {region_name}): **{corr_v:.4f}**")
                else:
                    st.write("Correlation (max |Capacity| vs peak Voltage): not enough data in this region.")

                peak_subset_sorted = peak_subset.sort_values(cycle_col)
                peak_subset_plot = (
                    peak_subset_sorted[peak_subset_sorted[cycle_col].isin(plot_cycle_set)]
                    if plot_cycle_set
                    else peak_subset_sorted
                )
                fig_peak = px.scatter(
                    peak_subset_plot,
                    x=cycle_col,
                    y="abs_dQdV",
                    color="dQdV",
                    color_continuous_scale="Viridis",
                    labels={cycle_col: "Cycle number", "abs_dQdV": "|dQ/dV|", "dQdV": "dQ/dV"},
                    title=f"{region_name}: Cycle vs |dQ/dV| (color = dQ/dV)",
                )
                fig_peak.update_traces(mode="lines+markers")
                fig_peak.update_traces(line=dict(color="black"))
                fig_peak.update_layout(
                    paper_bgcolor=PAPER_BG,
                    plot_bgcolor=PLOT_BG,
                    font=dict(color="black"),
                    xaxis=dict(
                        tickfont=dict(color="black"),
                        title=dict(font=dict(color="black")),
                        gridcolor="#e0e0e0",
                        zerolinecolor="#cccccc",
                    ),
                    yaxis=dict(
                        tickfont=dict(color="black"),
                        title=dict(font=dict(color="black")),
                        gridcolor="#e0e0e0",
                        zerolinecolor="#cccccc",
                    ),
                    coloraxis_colorbar=dict(
                        title=dict(text="dQ/dV", font=dict(color="black")),
                        tickfont=dict(color="black"),
                        outlinecolor="rgba(0,0,0,0)",
                        outlinewidth=0,
                        bgcolor=PAPER_BG,
                        bordercolor="rgba(0,0,0,0.12)",
                    ),
                )
                set_black_text(fig_peak)
                register_plot(fig_peak)
                region_figs.append(fig_peak)
                st.plotly_chart(fig_peak, use_container_width=True)

                fig_peak_volt = px.scatter(
                    peak_subset_plot,
                    x=cycle_col,
                    y="Voltage",
                    color="dQdV",
                    color_continuous_scale="Viridis",
                    labels={cycle_col: "Cycle number", "Voltage": "Peak voltage", "dQdV": "dQ/dV"},
                    title=f"{region_name}: Cycle vs peak voltage (color = dQ/dV)",
                )
                fig_peak_volt.update_traces(mode="lines+markers")
                fig_peak_volt.update_traces(line=dict(color="black"))
                fig_peak_volt.update_layout(
                    paper_bgcolor=PAPER_BG,
                    plot_bgcolor=PLOT_BG,
                    font=dict(color="black"),
                    xaxis=dict(
                        tickfont=dict(color="black"),
                        title=dict(font=dict(color="black")),
                        gridcolor="#e0e0e0",
                        zerolinecolor="#cccccc",
                    ),
                    yaxis=dict(
                        tickfont=dict(color="black"),
                        title=dict(font=dict(color="black")),
                        gridcolor="#e0e0e0",
                        zerolinecolor="#cccccc",
                    ),
                    coloraxis_colorbar=dict(
                        title=dict(text="dQ/dV", font=dict(color="black")),
                        tickfont=dict(color="black"),
                        outlinecolor="rgba(0,0,0,0)",
                        outlinewidth=0,
                        bgcolor=PAPER_BG,
                        bordercolor="rgba(0,0,0,0.12)",
                    ),
                )
                set_black_text(fig_peak_volt)
                register_plot(fig_peak_volt)
                region_figs.append(fig_peak_volt)
                st.plotly_chart(fig_peak_volt, use_container_width=True)
    if region_figs:
        for f in region_figs:
            if f not in st.session_state.get("plot_registry", []):
                st.session_state["plot_registry"].append(f)

    if peak_tables:
        merged_tbl = reduce(lambda l, r: pd.merge(l, r, on=cycle_col, how="outer"), peak_tables)
        merged_tbl[cycle_col] = pd.to_numeric(merged_tbl[cycle_col], errors="coerce")
        auc_store = st.session_state.get("summary_auc_df")
        if auc_store is not None and not auc_store.empty:
            auc_store = auc_store.copy()
            auc_store[cycle_col] = pd.to_numeric(auc_store[cycle_col], errors="coerce")
            merged_tbl = merged_tbl.merge(auc_store, on=cycle_col, how="left")
        st.markdown("---")
        st.markdown("<h2 style='text-align: center;'>Summary - ICA peaks</h2>", unsafe_allow_html=True)
        st.markdown("**ICA peak dQ/dV and peak Voltage for all regions**")
        st.dataframe(merged_tbl)
        if st.button("Save ICA summary", key="save_ica_summary_main"):
            save_dir = features_dir
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / selected_name
            try:
                merged_tbl.to_csv(save_path, index=False)
                st.success(f"Saved summary to {save_path}")
            except Exception as exc:  # pragma: no cover - defensive
                st.error(f"Could not save summary: {exc}")

    merged_corr = pd.DataFrame()
    # Correlation table for all regions (after plots)
    if regions and not peaks.empty:
        st.markdown("---")
        st.markdown(
            "<h2 style='text-align: center;'>Correlation Analysis</h2>",
            unsafe_allow_html=True,
        )
        st.subheader("HC1")
        st.table(st.session_state["hc1_table"])
        if st.button("Reset HC1 table", key=unique_key("reset_hc1_table")):
            st.session_state["hc1_table"] = pd.DataFrame(columns=["Region", "(max |Capacity| vs AUC)"])
            st.rerun()
        corr_rows = []
        region_map = {name: (x0, x1) for name, x0, x1, _ in regions}
        for name, (x0_r, x1_r) in region_map.items():
            peak_region = peaks[(peaks["Voltage"] >= x0_r) & (peaks["Voltage"] <= x1_r)]
            if peak_region.empty:
                corr_rows.append({"Region": name, "Corr |Cap| vs |dQ/dV|": "N/A", "Corr |Cap| vs peak V": "N/A"})
                continue
            peak_cycle_max = (
                peak_region.assign(abs_dQdV=np.abs(peak_region["dQdV"]))
                .groupby(cycle_col)["abs_dQdV"]
                .max()
            )
            peak_v_cycle_max = peak_region.groupby(cycle_col)["Voltage"].max()
            cap_cycle_max = cap_abs.set_index(cycle_col)["cap_abs"]
            joined_dq = pd.concat([cap_cycle_max, peak_cycle_max], axis=1, join="inner").dropna()
            joined_v = pd.concat([cap_cycle_max, peak_v_cycle_max], axis=1, join="inner").dropna()
            corr_dq = f"{joined_dq.corr().iloc[0, 1]:.4f}" if len(joined_dq) >= 2 else "N/A"
            corr_v = f"{joined_v.corr().iloc[0, 1]:.4f}" if len(joined_v) >= 2 else "N/A"
            corr_rows.append({"Region": name, "Corr |Cap| vs |dQ/dV|": corr_dq, "Corr |Cap| vs peak V": corr_v})
        if corr_rows:
            st.subheader("HC2")
            corr_df = pd.DataFrame(corr_rows)
            st.table(corr_df)
            if st.button("Reset HC2 table", key=unique_key("reset_hc2_table")):
                st.session_state["hc2_table_last"] = pd.DataFrame()
                st.rerun()
            hc1_df = st.session_state.get("hc1_table", pd.DataFrame())
            merged_corr = pd.merge(hc1_df, corr_df, on="Region", how="outer")
            numeric_corr = merged_corr.copy()
            if "Region" in numeric_corr.columns:
                numeric_corr = numeric_corr.set_index("Region")
            numeric_corr = numeric_corr.apply(pd.to_numeric, errors="coerce")
            if not numeric_corr.empty and numeric_corr.shape[1] > 0:
                # sort regions by mean correlation (descending)
                mean_sorted = numeric_corr.mean(axis=1).sort_values(ascending=False).index
                numeric_corr = numeric_corr.loc[mean_sorted]
                # Single radar chart with all regions
                metric_labels = list(numeric_corr.columns)
                fig_radar = go.Figure()
                colors = px.colors.qualitative.Set2
                for idx, (region_name, row) in enumerate(numeric_corr.iterrows()):
                    r_vals = row.values.tolist()
                    fig_radar.add_trace(
                        go.Scatterpolar(
                            r=r_vals + [r_vals[0]],
                            theta=metric_labels + [metric_labels[0]],
                            fill="toself",
                            name=str(region_name),
                            line=dict(color=colors[idx % len(colors)]),
                            marker=dict(color=colors[idx % len(colors)]),
                            opacity=0.7,
                        )
                    )
                fig_radar.update_layout(
                    title="Correlation radar – all regions",
                    polar=dict(
                        radialaxis=dict(
                            range=[max(0.0, float(numeric_corr.min().min())), 1.0],
                            showline=True,
                            linewidth=1,
                            gridcolor="#e0e0e0",
                        ),
                        angularaxis=dict(showline=True, linewidth=1, gridcolor="#e0e0e0"),
                    ),
                    showlegend=True,
                    paper_bgcolor=PAPER_BG,
                    font=dict(color="black"),
                    legend=dict(font=dict(color="black"), title_font=dict(color="black")),
                    height=600,
                    width=900,
                )
                register_plot(fig_radar)
                # Heatmap with cividis palette
                zmin_val = float(numeric_corr.min().min())
                heatmap_fig = px.imshow(
                    numeric_corr,
                    labels=dict(x="Metric", y="Region", color="Value"),
                    color_continuous_scale="Cividis",
                    zmin=zmin_val,
                    zmax=1.0,
                    aspect="auto",
                    text_auto=".2f",
                )
                heatmap_fig.update_traces(textfont=dict(color="black", family="Arial Black"))
                heatmap_fig.update_layout(
                    title="Correlation heatmap (HC1 + HC2)",
                    paper_bgcolor=PAPER_BG,
                    plot_bgcolor=PLOT_BG,
                    font=dict(color="black"),
                    xaxis=dict(title_font=dict(color="black"), tickfont=dict(color="black")),
                    yaxis=dict(title_font=dict(color="black"), tickfont=dict(color="black")),
                    coloraxis_colorbar=dict(title=dict(font=dict(color="black")), tickfont=dict(color="black")),
                    height=600,
                    width=900,
                )
                register_plot(heatmap_fig)
                col_radar, col_heat = st.columns(2)
                col_radar.plotly_chart(fig_radar, use_container_width=False)
                col_heat.plotly_chart(heatmap_fig, use_container_width=False)
    corr_msg_placeholder = st.empty()
    st.markdown(f"**Correlation results directory:** `{corr_results_dir}`")
    if st.button("Save correlations", key=unique_key("save_correlations")):
        save_dir = corr_results_dir
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / selected_name
        msg_type = "info"
        msg_text = f"Directory: {save_dir}"
        try:
            if merged_corr is None or merged_corr.empty:
                msg_type = "warning"
                msg_text = f"No correlation data to save yet. Directory: {save_dir}"
            else:
                merged_corr.to_csv(save_path, index=False)
                msg_type = "success"
                msg_text = f"Saved correlations to {save_path}\nDirectory: {save_dir}"
        except Exception as exc:  # pragma: no cover - defensive
            msg_type = "error"
            msg_text = f"Could not save correlations: {exc}"
        st.session_state["corr_save_message"] = (msg_type, msg_text)

    msg = st.session_state.get("corr_save_message")
    if msg:
        msg_type, msg_text = msg
        if msg_type == "success":
            corr_msg_placeholder.success(msg_text)
        elif msg_type == "warning":
            corr_msg_placeholder.warning(msg_text)
        elif msg_type == "error":
            corr_msg_placeholder.error(msg_text)
        else:
            corr_msg_placeholder.info(msg_text)
    st.markdown("---")
    if st.button("Save all plots as PDF", key="save_plots_pdf_main"):
        plots = st.session_state.get("plot_registry", [])
        # de-duplicate plots by object identity to avoid multiple saves of the same figure
        uniq_plots = []
        seen_ids = set()
        for fig in plots:
            fid = id(fig)
            if fid in seen_ids:
                continue
            seen_ids.add(fid)
            uniq_plots.append(fig)
        if not uniq_plots:
            st.info("No plots to save.")
        else:
            try:
                import kaleido  # noqa: F401
            except Exception:
                st.warning("Kaleido is required to export plots. Please install with `pip install kaleido` and retry.")
                return
            try:
                from PIL import Image

                images: list[Image.Image] = []
                save_logs: list[str] = []
                for fig in uniq_plots:
                    t0 = time.perf_counter()
                    fig_export = deepcopy(fig)
                    fig_export.update_layout(
                        paper_bgcolor="white",
                        plot_bgcolor="white",
                        font=dict(color="black"),
                    )
                    img_bytes = pio.to_image(fig_export, format="png", scale=2)
                    images.append(Image.open(BytesIO(img_bytes)).convert("RGB"))
                    title_txt = getattr(fig.layout.title, "text", "") or "untitled plot"
                    t1 = time.perf_counter()
                    save_logs.append(f"Saved plot '{title_txt}' in {t1 - t0:.2f}s")
                save_dir = plots_dir
                save_dir.mkdir(parents=True, exist_ok=True)
                save_path = save_dir / f"{selected_name}.pdf"
                images[0].save(save_path, save_all=True, append_images=images[1:])
                st.success(f"Saved all plots to {save_path}")
                if save_logs:
                    st.write("Per-plot save times:")
                    for log in save_logs:
                        st.write(log)
            except ValueError as exc:
                if "kaleido" in str(exc).lower():
                    st.warning("Kaleido is required to export plots. Please install with `pip install kaleido` and retry.")
                else:
                    st.error(f"Could not save plots to PDF: {exc}")
            except Exception as exc:  # pragma: no cover - defensive
                st.error(f"Could not save plots to PDF: {exc}")
