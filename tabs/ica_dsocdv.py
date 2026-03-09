from pathlib import Path

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from scipy.signal import savgol_filter


def _extract_cell_id(name: str) -> str | None:
    parts = name.split("_")
    if len(parts) >= 2 and parts[-2].isdigit() and len(parts[-2]) == 4:
        return parts[-2]
    match = re.search(r"(?:^|_)(\d{4})(?:_|$)", name)
    if match:
        return match.group(1)
    return None


def compute_dsoc_dv(
    df,
    cycle_col="cont_cycle",
    cap_col="Capacity(Ah)",
    volt_col="__volt__",
    time_col="Absolute time",
    step_col=None,
    discharge_filter="dis",
    soc_min=0.05,
    soc_max=0.95,
    dsoc=0.001,
    sg_window=51,
    sg_poly=3,
    eps_dv_dsoc=1e-6,
):
    d = df.copy()
    if step_col is not None:
        d = d[d[step_col].astype(str).str.contains(discharge_filter, case=False, na=False)].copy()
    d = d.dropna(subset=[cycle_col, cap_col, volt_col]).copy()
    if time_col in d.columns:
        d = d.sort_values([cycle_col, time_col])
    else:
        d = d.sort_values([cycle_col, cap_col])
    soc_grid = np.arange(soc_min, soc_max + dsoc / 2, dsoc)
    out = []
    for cyc, g in d.groupby(cycle_col, sort=False):
        g = g[[cap_col, volt_col]].dropna().copy()
        if len(g) < 20:
            continue
        q_max = g[cap_col].max()
        q_min = g[cap_col].min()
        denom = (q_max - q_min)
        if denom == 0 or np.isnan(denom):
            continue
        g["soc"] = (g[cap_col] - q_min) / denom
        g["soc"] = g["soc"].clip(0, 1)
        g = g.sort_values("soc", ascending=False)
        g = g.drop_duplicates(subset=["soc"], keep="first")
        soc = g["soc"].to_numpy()
        v = g[volt_col].to_numpy()
        if soc.max() < soc_min or soc.min() > soc_max:
            continue
        soc_a = soc[::-1]
        v_a = v[::-1]
        v_grid = np.interp(soc_grid, soc_a, v_a)
        w = int(sg_window)
        if w % 2 == 0:
            w += 1
        if w >= len(v_grid):
            w = len(v_grid) - 1 if (len(v_grid) - 1) % 2 == 1 else len(v_grid) - 2
        if w >= 5:
            v_smooth = savgol_filter(v_grid, window_length=w, polyorder=min(sg_poly, w - 1))
        else:
            v_smooth = v_grid
        dv_dsoc = np.gradient(v_smooth, soc_grid)
        dv_dsoc[np.abs(dv_dsoc) < eps_dv_dsoc] = np.nan
        dsoc_dv = 1.0 / dv_dsoc
        out.append(
            pd.DataFrame(
                {
                    cycle_col: cyc,
                    "soc_grid": soc_grid,
                    "volt_smooth": v_smooth,
                    "dv_dsoc": dv_dsoc,
                    "dsoc_dv": dsoc_dv,
                }
            )
        )
    if not out:
        return pd.DataFrame(columns=[cycle_col, "soc_grid", "volt_smooth", "dv_dsoc", "dsoc_dv"])
    return pd.concat(out, ignore_index=True)


@st.cache_data(show_spinner=False)
def _read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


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

    def _store_fig(fig: plt.Figure, dod_key: str) -> None:
        st.session_state.setdefault("dsoc_figs_by_dod", {}).setdefault(dod_key, []).append(fig)

    make_details_path = Path("/home/kcv/Desktop/ICA_Feature_Analysis/data/additional_summary/Make_details.csv")
    make_details_df = pd.DataFrame()
    if make_details_path.exists():
        try:
            make_details_df = _read_csv(str(make_details_path))
        except Exception:
            make_details_df = pd.DataFrame()

    if not make_details_df.empty and "make" in make_details_df.columns:
        make_options = make_details_df["make"].astype(str).tolist()
        selected_make = st.session_state.get("selected_make")
        if not selected_make or selected_make not in make_options:
            selected_make = make_options[0]
        make_row = make_details_df[make_details_df["make"].astype(str) == str(selected_make)]
        if not make_row.empty:
            row = make_row.iloc[0]
            data_dir = Path(str(row.get("data", "")))
            summary_path = Path(str(row.get("Summary_sheet", "")))
        else:
            data_dir = Path("/home/kcv/Desktop/ICA_Feature_Analysis/data/REPT/post_processed")
            summary_path = Path("/home/kcv/Desktop/ICA_Feature_Analysis/data/additional_summary/Longterm_Testing_Summary _REPT.csv")
    else:
        data_dir = Path("/home/kcv/Desktop/ICA_Feature_Analysis/data/REPT/post_processed")
        summary_path = Path("/home/kcv/Desktop/ICA_Feature_Analysis/data/additional_summary/Longterm_Testing_Summary _REPT.csv")

    with st.sidebar:
        st.header("Controls (dSOC/dV)")
        st.session_state.setdefault("dsoc_step", 0.001)
        dv = st.number_input(
            "ΔSOC step",
            min_value=1e-6,
            step=0.0005,
            format="%.6f",
            key="dsoc_step",
        )
        st.session_state.setdefault("dsoc_min", 0.05)
        st.session_state.setdefault("dsoc_max", 0.95)
        soc_min = st.number_input("SOC min", step=0.01, format="%.2f", key="dsoc_min")
        soc_max = st.number_input("SOC max", step=0.01, format="%.2f", key="dsoc_max")
        use_sg = st.checkbox("Apply Sav-Gol", value=True, key="dsoc_use_sg")
        window = st.slider(
            "SG window (odd)",
            min_value=3,
            max_value=101,
            value=SG_WINDOW_DEFAULT,
            step=2,
            key="dsoc_sg_window",
        )
        poly = st.slider(
            "SG poly order",
            min_value=2,
            max_value=5,
            value=SG_POLY_DEFAULT,
            step=1,
            key="dsoc_sg_poly",
        )
        min_span = st.number_input(
            "Min SOC span per cycle",
            min_value=0.0,
            value=MIN_V_SPAN_DEFAULT,
            step=0.01,
            format="%.3f",
            key="dsoc_min_span",
        )
        plot_every = st.number_input(
            "Plot every nth cycle",
            min_value=1,
            value=int(st.session_state.get("dsoc_plot_every", 10)),
            step=1,
            key="dsoc_plot_every",
        )

    if not summary_path.exists():
        st.warning(f"Summary file not found: {summary_path}")
        return

    summary_df = _read_csv(str(summary_path))
    if "cell_name" not in summary_df.columns or "dod" not in summary_df.columns:
        st.warning("Summary sheet missing required columns: cell_name, dod.")
        return
    summary_df["cell_name"] = summary_df["cell_name"].astype(str).str.zfill(4)

    csv_files = [Path(p) for p in _list_csv_files(str(data_dir))]
    if not csv_files:
        st.warning(f"No CSV files found in {data_dir}")
        return

    file_meta = []
    for p in csv_files:
        cell_id = _extract_cell_id(p.stem)
        dod = None
        if cell_id:
            match = summary_df[summary_df["cell_name"] == cell_id]
            if not match.empty:
                dod = match.iloc[0]["dod"]
        file_meta.append({"name": p.name, "path": p, "cell_id": cell_id, "dod": dod})
    file_meta_df = pd.DataFrame(file_meta)

    dod_values = sorted([d for d in summary_df["dod"].dropna().unique()])
    if not dod_values:
        st.warning("No DoD values found in summary sheet.")
        return

    dod_values = [
        d for d in dod_values
        if not file_meta_df[file_meta_df["dod"] == d]["cell_id"].dropna().empty
    ]
    if not dod_values:
        st.warning("No DoD values with available cells were found.")
        return

    st.markdown("---")
    st.markdown(
        "<h3 style='text-align: center;'>ICA (dSOC/dV)</h3>",
        unsafe_allow_html=True,
    )

    st.session_state["dsoc_dods_order"] = list(dod_values)
    header_cols = st.columns(len(dod_values))
    selected_cells: list[str | None] = []
    for col, dod in zip(header_cols, dod_values):
        with col:
            st.markdown(f"<h4 style='text-align: center;'>DoD: {dod}</h4>", unsafe_allow_html=True)
            dod_files = file_meta_df[file_meta_df["dod"] == dod]
            cell_options = dod_files["cell_id"].dropna().astype(str).unique().tolist()
            if cell_options:
                sel = st.selectbox(
                    f"Cell ({dod})",
                    options=cell_options,
                    index=0,
                    key=f"dsoc_cell_{dod}",
                )
                selected_cells.append(sel)
            else:
                selected_cells.append(None)

    container_cols = st.columns(len(dod_values))

    for col, dod, selected_cell in zip(container_cols, dod_values, selected_cells):
        dod_files = file_meta_df[file_meta_df["dod"] == dod]
        if not selected_cell:
            with col:
                st.info("No cell available for this DoD.")
            continue
        selected_row = dod_files[dod_files["cell_id"] == selected_cell].head(1)
        if selected_row.empty:
            continue
        selected_path = Path(selected_row.iloc[0]["path"])
        try:
            df = _read_csv(str(selected_path))
        except Exception as exc:
            with col:
                st.warning(f"Could not read {selected_path}: {exc}")
            continue

        if "cont_cycle" not in df.columns or "__volt__" not in df.columns or "soc" not in df.columns:
            with col:
                st.warning("Missing required columns: cont_cycle, __volt__, soc.")
            continue
        if "Capacity(Ah)" not in df.columns:
            with col:
                st.warning("Missing Capacity(Ah) for voltage vs abs capacity plot.")
            continue

        cycle_col = "cont_cycle"
        volt_col = "__volt__"
        cap_col = "Capacity(Ah)"

        cap_cycle = (
            df.assign(cap_abs=df[cap_col].abs())
            .groupby(cycle_col, as_index=False)["cap_abs"]
            .max()
        )
        fig_cap_cycle, ax_cap_cycle = plt.subplots(figsize=(6, 3.5), constrained_layout=True)
        ax_cap_cycle.plot(
            cap_cycle[cycle_col],
            cap_cycle["cap_abs"],
            marker="o",
            linestyle="-",
            markersize=2.5,
            linewidth=1.0,
        )
        deg_pct = np.nan
        if not cap_cycle.empty:
            base_row = cap_cycle[cap_cycle[cycle_col] == 4]
            if base_row.empty:
                first = cap_cycle["cap_abs"].iloc[0]
            else:
                first = base_row["cap_abs"].iloc[0]
            last = cap_cycle["cap_abs"].iloc[-1]
            if pd.notna(first) and pd.notna(last) and first != 0:
                deg_pct = (1 - (last / first)) * 100.0
        if np.isfinite(deg_pct):
            title = f"Max |Capacity| vs Cycle (cell {selected_cell}) - deg {deg_pct:.2f}%"
        else:
            title = f"Max |Capacity| vs Cycle (cell {selected_cell})"
        ax_cap_cycle.set_title(title)
        ax_cap_cycle.set_xlabel("Cycle number")
        ax_cap_cycle.set_ylabel("Max |Capacity| (Ah)")
        with col:
            st.pyplot(fig_cap_cycle, use_container_width=True)
            _store_fig(fig_cap_cycle, str(dod))

        if "soh_rel" in df.columns:
            soh_cycle = df.groupby(cycle_col, as_index=False)["soh_rel"].max()
            fig_soh, ax_soh = plt.subplots(figsize=(6, 3.5), constrained_layout=True)
            ax_soh.plot(
                soh_cycle[cycle_col],
                soh_cycle["soh_rel"],
                marker="o",
                linestyle="-",
                markersize=2.5,
                linewidth=1.0,
            )
            ax_soh.set_title(f"SoH rel vs Cycle (cell {selected_cell})")
            ax_soh.set_xlabel("Cycle number")
            ax_soh.set_ylabel("SoH rel")
            with col:
                st.pyplot(fig_soh, use_container_width=True)
                _store_fig(fig_soh, str(dod))

        cap_df_abs = df.assign(cap_abs=df[cap_col].abs())
        fig_cap, ax_cap = plt.subplots(figsize=(6, 4), constrained_layout=True)
        cycles_vals = pd.to_numeric(cap_df_abs[cycle_col], errors="coerce")
        sc = ax_cap.scatter(
            cap_df_abs[volt_col],
            cap_df_abs["cap_abs"],
            c=cycles_vals,
            cmap="viridis",
            s=6,
            alpha=0.8,
        )
        ax_cap.set_title(f"Voltage vs |Capacity| (cell {selected_cell})")
        ax_cap.set_xlabel("Voltage")
        ax_cap.set_ylabel("|Capacity| (Ah)")
        cbar = fig_cap.colorbar(sc, ax=ax_cap)
        cbar.set_label("Cycle number")
        with col:
            st.pyplot(fig_cap, use_container_width=True)
            _store_fig(fig_cap, str(dod))

        agg = compute_dsoc_dv(
            df,
            cycle_col=cycle_col,
            cap_col=cap_col,
            volt_col=volt_col,
            time_col="Absolute time",
            step_col=None,
            soc_min=soc_min,
            soc_max=soc_max,
            dsoc=dv,
            sg_window=window,
            sg_poly=poly,
        )
        if agg.empty:
            with col:
                st.warning("No SOC-V data for selected cell.")
                st.warning("No dSOC/dV data for selected cell.")
            continue

        cycles = pd.to_numeric(agg[cycle_col], errors="coerce").dropna().unique().tolist()
        cycles = sorted(cycles)
        plot_every = int(st.session_state.get("dsoc_plot_every", 10))
        plot_cycles = cycles[:: max(1, plot_every)]
        # Build SOC vs Voltage from original data (no dsoc step)
        df_soc = df[[cycle_col, cap_col, volt_col]].dropna().copy()
        q_max = df_soc.groupby(cycle_col)[cap_col].transform('max')
        q_min = df_soc.groupby(cycle_col)[cap_col].transform('min')
        denom = (q_max - q_min)
        df_soc = df_soc[denom != 0].copy()
        df_soc['soc_raw'] = (df_soc[cap_col] - q_min) / denom
        df_soc['soc_raw'] = df_soc['soc_raw'].clip(0, 1)
        fig_soc, ax_soc = plt.subplots(figsize=(6, 4), constrained_layout=True)
        if not df_soc.empty:
            full_cycles = pd.to_numeric(df_soc[cycle_col], errors="coerce").dropna().unique().tolist()
            full_cycles = sorted(full_cycles)
            full_plot_cycles = full_cycles[:: max(1, plot_every)]
            norm = Normalize(vmin=min(full_plot_cycles), vmax=max(full_plot_cycles)) if full_plot_cycles else None
            for cyc in full_plot_cycles:
                sub = df_soc[df_soc[cycle_col] == cyc].copy()
                if sub.empty:
                    continue
                sub = sub.sort_values("soc_raw")
                sub = sub.drop_duplicates(subset=["soc_raw"], keep="first")
                x = sub[volt_col].to_numpy()
                y = sub["soc_raw"].to_numpy()
                if x.size < 2:
                    continue
                points = np.array([x, y]).T.reshape(-1, 1, 2)
                segments = np.concatenate([points[:-1], points[1:]], axis=1)
                lc = LineCollection(segments, cmap="viridis", norm=norm)
                lc.set_array(np.full(len(segments), cyc))
                lc.set_linewidth(1.0)
                ax_soc.add_collection(lc)
            if full_plot_cycles:
                cbar = fig_soc.colorbar(
                    plt.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=ax_soc
                )
                cbar.set_label("Cycle number")
            ax_soc.autoscale()
            ax_soc.axhline(soc_min, color="red", linestyle="--", linewidth=1.0)
            ax_soc.axhline(soc_max, color="red", linestyle="--", linewidth=1.0)
            x_min = ax_soc.get_xlim()[0]
            ax_soc.annotate(
                f"SOC min {soc_min:.2f}",
                xy=(x_min, soc_min),
                xytext=(6, -10),
                textcoords="offset points",
                color="red",
                fontsize=8,
                ha="left",
                va="top",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7),
            )
            ax_soc.annotate(
                f"SOC max {soc_max:.2f}",
                xy=(x_min, soc_max),
                xytext=(6, 6),
                textcoords="offset points",
                color="red",
                fontsize=8,
                ha="left",
                va="bottom",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7),
            )
            ax_soc.set_title(f"SOC vs Voltage (cell {selected_cell})")
            ax_soc.set_xlabel("Voltage")
            ax_soc.set_ylabel("SOC")
        with col:
            st.pyplot(fig_soc, use_container_width=True)
            _store_fig(fig_soc, str(dod))

        fig_dsoc, ax_dsoc = plt.subplots(figsize=(6, 4), constrained_layout=True)
        if plot_cycles:
            norm = Normalize(vmin=min(plot_cycles), vmax=max(plot_cycles))
            for cyc in plot_cycles:
                sub = agg[agg[cycle_col] == cyc]
                if sub.empty:
                    continue
                x = sub["volt_smooth"].to_numpy()
                y = sub["dsoc_dv"].to_numpy()
                if x.size < 2:
                    continue
                points = np.array([x, y]).T.reshape(-1, 1, 2)
                segments = np.concatenate([points[:-1], points[1:]], axis=1)
                lc = LineCollection(segments, cmap="viridis", norm=norm)
                lc.set_array(np.full(len(segments), cyc))
                lc.set_linewidth(1.0)
                ax_dsoc.add_collection(lc)
            cbar = fig_dsoc.colorbar(
                plt.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=ax_dsoc
            )
            cbar.set_label("Cycle number")
            ax_dsoc.autoscale()
        ax_dsoc.set_title(f"dSOC/dV (cell {selected_cell})")
        ax_dsoc.set_xlabel("Voltage")
        ax_dsoc.set_ylabel("dSOC/dV")
        with col:
            st.pyplot(fig_dsoc, use_container_width=True)
            _store_fig(fig_dsoc, str(dod))

        auc_rows = []
        for cyc, sub in agg.groupby(cycle_col):
            sub = sub.sort_values("soc_grid")
            sub = sub[(sub["soc_grid"] >= soc_min) & (sub["soc_grid"] <= soc_max)]
            x = sub["soc_grid"].to_numpy()
            y = sub["dsoc_dv"].to_numpy()
            if x.size < 2:
                continue
            auc_val = np.trapezoid(y, x)
            auc_rows.append({cycle_col: cyc, "auc_dsoc_dv": auc_val})
        auc_df = pd.DataFrame(auc_rows)
        fig_auc, ax_auc = plt.subplots(figsize=(6, 3.5), constrained_layout=True)
        if not auc_df.empty:
            ax_auc.plot(
                auc_df[cycle_col],
                auc_df["auc_dsoc_dv"],
                marker="o",
                linestyle="-",
                markersize=2.5,
                linewidth=1.0,
            )
        ax_auc.set_title(f"AUC dSOC/dV vs Cycle (cell {selected_cell})")
        ax_auc.set_xlabel("Cycle number")
        ax_auc.set_ylabel("AUC dSOC/dV")
        with col:
            st.pyplot(fig_auc, use_container_width=True)
            _store_fig(fig_auc, str(dod))

        if "soh_rel" in df.columns:
            soh_df = df.groupby(cycle_col, as_index=False)["soh_rel"].max()
            corr_df = auc_df.merge(soh_df, on=cycle_col, how="inner")
            if not corr_df.empty:
                q1 = corr_df["auc_dsoc_dv"].quantile(0.25)
                q3 = corr_df["auc_dsoc_dv"].quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:
                    lo = q1 - 1.5 * iqr
                    hi = q3 + 1.5 * iqr
                    corr_df = corr_df[(corr_df["auc_dsoc_dv"] >= lo) & (corr_df["auc_dsoc_dv"] <= hi)]
            corr_val = (
                corr_df["auc_dsoc_dv"].corr(corr_df["soh_rel"])
                if len(corr_df) >= 2
                else np.nan
            )
            fig_corr, ax_corr = plt.subplots(figsize=(6, 3.5), constrained_layout=True)
            ax_corr.scatter(
                corr_df["soh_rel"],
                corr_df["auc_dsoc_dv"],
                s=12,
                alpha=0.8,
            )
            title = f"AUC dSOC/dV vs SoH rel (cell {selected_cell})"
            if np.isfinite(corr_val):
                title += f" (r={corr_val:.3f})"
            ax_corr.set_title(title)
            ax_corr.set_xlabel("SoH rel")
            ax_corr.set_ylabel("AUC dSOC/dV")
            with col:
                st.pyplot(fig_corr, use_container_width=True)
                _store_fig(fig_corr, str(dod))
        else:
            with col:
                st.warning("soh_rel not found for correlation plot.")
