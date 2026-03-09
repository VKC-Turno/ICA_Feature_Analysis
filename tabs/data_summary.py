from pathlib import Path

import re
import pandas as pd
import plotly.express as px
import streamlit as st


def _extract_cell_id(name: str) -> str | None:
    parts = name.split("_")
    if len(parts) >= 2 and parts[-2].isdigit() and len(parts[-2]) == 4:
        return parts[-2]
    match = re.search(r"(?:^|_)(\d{4})(?:_|$)", name)
    if match:
        return match.group(1)
    return None


@st.cache_data(show_spinner=False)
def _read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def _list_csv_files(data_dir: str) -> list[str]:
    return [str(p) for p in sorted(Path(data_dir).glob("*.csv"))]


def render() -> None:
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

    st.caption(f"Debug: make={selected_make} data_dir={data_dir} summary={summary_path}")

    if not summary_path.exists():
        st.warning(f"Summary file not found: {summary_path}")
        return

    summary_df = _read_csv(str(summary_path))
    if "cell_name" not in summary_df.columns or "dod" not in summary_df.columns:
        st.warning("Summary sheet missing required columns: cell_name, dod.")
        return

    summary_df["cell_name"] = summary_df["cell_name"].astype(str).str.zfill(4)
    dod_values = summary_df["dod"].dropna().unique().tolist()
    if not dod_values:
        st.warning("No DoD values found in summary sheet.")
        return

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
        file_meta.append({"path": p, "cell_id": cell_id, "dod": dod})
    file_meta_df = pd.DataFrame(file_meta)

    plotted_any = False
    for dod in sorted(dod_values):
        dod_files = file_meta_df[file_meta_df["dod"] == dod]
        if dod_files.empty:
            continue

        rows = []
        for _, row in dod_files.iterrows():
            if not row["path"] or pd.isna(row["path"]):
                continue
            try:
                df = _read_csv(str(row["path"]))
            except Exception:
                continue
            if "cont_cycle" not in df.columns or "Capacity(Ah)" not in df.columns:
                continue
            cycle_col = "cont_cycle"
            cap_col = "Capacity(Ah)"
            time_col = None
            if "absolute time" in df.columns:
                time_col = "absolute time"
            elif "absolute_time" in df.columns:
                time_col = "absolute_time"
            elif "Absolute time" in df.columns:
                time_col = "Absolute time"

            g = (
                df.assign(cap_abs=df[cap_col].abs())
                .groupby(cycle_col, as_index=False)
                .agg(
                    max_abs_capacity=("cap_abs", "max"),
                    max_time=(time_col, "max") if time_col else ("cap_abs", "size"),
                )
            )
            if time_col:
                g["max_time_dt"] = pd.to_datetime(g["max_time"], errors="coerce")
                g = g[g["max_time_dt"].dt.year >= 2025]
            initial_cap = g["max_abs_capacity"].iloc[0] if not g.empty else 1.0
            if "soh_rel" in df.columns:
                soh_rel_series = df.groupby(cycle_col)["soh_rel"].max()
                g = g.merge(soh_rel_series, left_on=cycle_col, right_index=True, how="left")
            else:
                g["soh_rel"] = g["max_abs_capacity"] / initial_cap * 100.0

            if "soh_abs" in df.columns:
                soh_abs_series = df.groupby(cycle_col)["soh_abs"].max()
                g = g.merge(soh_abs_series, left_on=cycle_col, right_index=True, how="left")
            else:
                g["soh_abs"] = g["max_abs_capacity"] / 72.0 * 100.0
            g["cell"] = row["cell_id"] or "unknown"
            rows.append(g)

        if not rows:
            continue

        plot_df = pd.concat(rows, ignore_index=True)
        deg_map = {}
        for cell_id, sub in plot_df.groupby("cell"):
            sub = sub.sort_values(cycle_col)
            if sub.empty:
                continue
            base_row = sub[sub[cycle_col] == 4]
            if base_row.empty:
                first = sub["max_abs_capacity"].iloc[0]
            else:
                first = base_row["max_abs_capacity"].iloc[0]
            last = sub["max_abs_capacity"].iloc[-1]
            if pd.isna(first) or pd.isna(last) or first == 0:
                deg = np.nan
            else:
                deg = (1 - (last / first)) * 100.0
            if pd.isna(deg):
                deg_map[cell_id] = f"{cell_id} (deg: n/a)"
            else:
                deg_map[cell_id] = f"{cell_id} (deg: {deg:.2f}%)"
        plot_df["cell_label"] = plot_df["cell"].map(deg_map).fillna(plot_df["cell"].astype(str))
        plotted_any = True
        st.markdown("---")
        st.markdown(f"<h3 style='text-align: center;'>DoD: {dod}</h3>", unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)

        fig1 = px.scatter(
            plot_df,
            x="max_time",
            y="max_abs_capacity",
            color="cell",
            labels={"max_time": "Absolute time", "max_abs_capacity": "max |Capacity| (Ah)"},
            title="Max |Capacity| vs Time",
            render_mode="svg",
        )
        fig1.update_traces(marker=dict(size=3))
        c1.plotly_chart(fig1, use_container_width=True, key=f"ds_fig1_{dod}")

        fig2 = px.line(
            plot_df,
            x=cycle_col,
            y="max_abs_capacity",
            color="cell_label",
            labels={cycle_col: "cycle no", "max_abs_capacity": "max |Capacity| (Ah)"},
            title="Max |Capacity| vs Cycle no",
            render_mode="svg",
        )
        fig2.update_traces(mode="lines+markers", marker=dict(size=2))
        c2.plotly_chart(fig2, use_container_width=True, key=f"ds_fig2_{dod}")

        fig3 = px.line(
            plot_df,
            x=cycle_col,
            y="soh_rel",
            color="cell",
            labels={cycle_col: "cycle no", "soh_rel": "SoH rel (%)"},
            title="SoH rel vs Cycle no",
            render_mode="svg",
        )
        fig3.update_traces(mode="lines+markers", marker=dict(size=2))
        c3.plotly_chart(fig3, use_container_width=True, key=f"ds_fig3_{dod}")

        fig4 = px.line(
            plot_df,
            x=cycle_col,
            y="soh_abs",
            color="cell",
            labels={cycle_col: "cycle no", "soh_abs": "SoH abs (%)"},
            title="SoH abs vs Cycle no",
            render_mode="svg",
        )
        fig4.update_traces(mode="lines+markers", marker=dict(size=2))
        c4.plotly_chart(fig4, use_container_width=True, key=f"ds_fig4_{dod}")

    if not plotted_any:
        st.warning("No plots rendered. Check that files include cont_cycle, Capacity(Ah), and a valid DoD mapping.")
