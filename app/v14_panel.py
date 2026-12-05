"""08 · V1.4 corrective evidence. Renders from committed, hash-verified results; needs no archived outputs."""
from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from app import v14_evidence as ev

ROOT = Path(__file__).resolve().parents[1]
BLUE, GREY, AMBER = "#005EB8", "#768692", "#ED8B00"
BENCHMARK_LABELS = {"E01":"Latest published attendance", "E01b":"Month-length adjusted baseline", "E01c":"Calendar-adjusted 3-month average", "E02":"Core Gradient Boosting", "E03":"Raw-feature Gradient Boosting", "E05":"Hybrid Gradient Boosting + clustering"}


def _chart(c):
    st.altair_chart(c.configure_axis(labelFontSize=12, titleFontSize=12, labelLimit=320, labelOverlap=False)
                    .configure_view(stroke=None), use_container_width=True)


def render(engine=None):
    st.header("08 · V1.4 corrective evidence")
    st.caption("Retrospectively introduced analyses responding to the V1.3 audit. They do not replace the locked "
               "N17–N23 results and were not used to select or tune any model.")
    try:
        data = ev.load_all(ROOT)
        repro = ev.reproducibility(ROOT)
    except (OSError, ValueError, KeyError) as exc:
        st.info("V1.4 results unavailable or not verified. First run python scripts/repair_v14_evidence.py (diagnostic); use --apply only for verified line-ending repairs. Restore original evidence if other mismatches remain.")
        st.caption(f"{type(exc).__name__}: {exc}")
        return
    tabs = st.tabs(["Reproducibility", "Benchmarks", "Interval reliability (N24)", "Rule behaviour (N25)", "Evidence gaps"])

    with tabs[0]:
        r = repro["reproduction"]
        a, b, c = st.columns(3)
        a.metric("M06 reproduction", "Content identical" if repro["canonical_content_identical"] else "Differs")
        b.metric("Identical columns", f'{repro["column_summary"]["identical_columns"]}/{repro["column_summary"]["columns_compared"]}')
        c.metric("Rows compared", f'{repro["column_summary"]["rows_rebuilt"]:,}')
        st.write("The archived M06 file was produced on Windows. The byte difference from a Linux rebuild is fully "
                 "explained by CRLF line endings and by `source_sha256`, which hashes the raw files as checked out "
                 "with CRLF conversion. Re-applying both effects reproduces the archived SHA-256 exactly.")
        st.caption(f'Status: {r["status"]} · archived SHA-256 {r["manifest_sha256"][:12]}… · comparison source: '
                   f'{repro["archived_comparison_source"]}')

    with tabs[1]:
        m = data["benchmarks"]["tables"]["metrics"].copy()
        m["Benchmark"] = m.experiment.map(BENCHMARK_LABELS).fillna(m.experiment)
        st.write("Compare simple forecasting methods that require no trained machine learning model. MAE is the average error in attendances per provider-month; WAPE is the absolute error relative to total actual demand.")
        st.caption("2025: 1,452 provider-months; January–September 2026: 1,086 provider-months. Both periods cover 121 provider codes.")
        m["Period"] = m.split.map({"validation": "2025 validation", "test": "2026 retrospective"})
        _chart(alt.Chart(m).mark_bar().encode(
            x=alt.X("Benchmark:N", title=None, sort=[BENCHMARK_LABELS[k] for k in ("E01","E01b","E01c")],axis=alt.Axis(labelAngle=-20)),
            xOffset="Period:N", y=alt.Y("mae:Q", title="MAE (attendances)"),
            color=alt.Color("Period:N", scale=alt.Scale(range=[GREY, BLUE])),
            tooltip=["Benchmark", "Period", alt.Tooltip("mae:Q", format=",.1f"), alt.Tooltip("wape_pct:Q", format=".2f")]
        ).properties(height=280))
        rec = data["benchmarks"]["tables"]["recorded_validation_mae"]
        st.write("**2025 validation MAE (same 1,452 rows):** ML values from the committed N18 frozen specification")
        val = pd.concat([m.loc[m.split.eq("validation"), ["experiment", "mae"]].rename(columns={"mae": "validation_mae"}),
                         rec.loc[rec.experiment.ne("E01"), ["experiment", "validation_mae_recorded_n18_frozen_spec"]]
                         .rename(columns={"validation_mae_recorded_n18_frozen_spec": "validation_mae"})])
        val["experiment"] = val.experiment.map(BENCHMARK_LABELS).fillna(val.experiment)
        st.table(val.sort_values("validation_mae").round(1).reset_index(drop=True).rename(columns={"experiment":"Model","validation_mae":"Validation MAE"}))
        st.warning("E01b and E01c were introduced after the N17/N18 results were known. On 2025 validation E01c "
                   "(511.7) had lower MAE than every locked ML configuration (530.4–538.1).")
        boot = data["benchmarks"]["tables"]["paired_provider_bootstrap"]
        st.write("**Paired provider-block bootstrap** (2,000 replicates; negative = first model better)")
        st.dataframe(boot[["split", "model_a", "model_b", "mae_diff", "mae_diff_ci_low", "mae_diff_ci_high",
                           "mae_ci_excludes_zero"]].round(1), hide_index=True, use_container_width=True)
        st.caption(data["benchmarks"]["metadata"]["ml_comparison"])

    with tabs[2]:
        s = data["n24_reliability"]["tables"]["coverage_by_size_fifth"]
        level = st.radio("Nominal level", [0.8, 0.95], format_func=lambda v: f"{v:.0%}", horizontal=True, key="v14_level")
        exp = st.selectbox("Benchmark", ["E01", "E01b", "E01c"], index=2, format_func=BENCHMARK_LABELS.get, key="v14_exp")
        view = s.loc[s.level.eq(level) & s.experiment.eq(exp)]
        base = alt.Chart(view).encode(x=alt.X("size_fifth:O", title="Provider size fifth (1 = smallest)"),
                                      y=alt.Y("coverage:Q", title="Empirical coverage", axis=alt.Axis(format="%"),
                                              scale=alt.Scale(domain=[0.5, 1])),
                                      color=alt.Color("method:N", title="Calibration"))
        rule = alt.Chart(pd.DataFrame({"y": [level]})).mark_rule(strokeDash=[5, 4], color=GREY).encode(y="y:Q")
        _chart((base.mark_line(point=True) + rule).properties(height=300))
        sel = data["n24_reliability"]["tables"]["development_selection_2025"]
        st.write("**Pre-2026 development preference** (calibrate Jan–Jun 2025, evaluate Jul–Nov 2025):")
        st.dataframe(sel.round(3), hide_index=True, use_container_width=True)
        st.caption("No method is uniformly calibrated: relative and log intervals correct the largest trusts but "
                   "under-cover the smallest fifth. The 2026 period was not used to choose a method.")

    with tabs[3]:
        r05 = data["n25_decision_population"]["tables"]["r05_usefulness_by_tolerance"]
        r = r05.loc[r05.level.eq(0.8)]
        long = r.melt(id_vars=["experiment", "width_tolerance_pct"], value_vars=["miss_rate_fired_pct", "miss_rate_not_fired_pct"],
                      var_name="group", value_name="miss_rate")
        long["group"] = long.group.map({"miss_rate_fired_pct": "R05 fired", "miss_rate_not_fired_pct": "R05 not fired"})
        _chart(alt.Chart(long.dropna()).mark_line(point=True).encode(
            x=alt.X("width_tolerance_pct:Q", title="R05 width tolerance (%)"),
            y=alt.Y("miss_rate:Q", title="Actual outside 80% interval (%)"),
            color=alt.Color("group:N", scale=alt.Scale(range=[BLUE, AMBER])), strokeDash="experiment:N",
            tooltip=["experiment", "group", "width_tolerance_pct", alt.Tooltip("miss_rate:Q", format=".1f")]).properties(height=280))
        st.write("Under fixed-width intervals R05 fires mainly for small trusts, whose intervals are over-wide. "
                 "Forecasts it does **not** flag missed their interval more often than those it flags.")
        cap = data["n25_decision_population"]["tables"]["capacity_rule_outcomes_hypothetical"]
        st.write("**R11–R14 against hypothetical capacity** (capacity = same month last year × (1 + g); not NHS data)")
        st.dataframe(cap.loc[cap.level.eq(0.8)].round(1), hide_index=True, use_container_width=True)
        st.caption("Operational-profile rules R04, R07 and R08 were not evaluable (archived clustering outputs absent); "
                   "R15 therefore cannot fire in this population run.")

    with tabs[4]:
        st.write("**V1.4 evidence availability at the time of analysis**")
        st.caption("This describes availability at the time of the analysis. Current file presence is shown separately.")
        req = data["benchmarks"]["metadata"]["archived_ml_evidence"]
        required=req.get("required_files",{})
        if required:
            st.write("**Current local file presence (not a hash verification)**")
            st.table(pd.DataFrame([{"Evidence":name,"File present":(ROOT/path).is_file()} for name,path in required.items()]))
            st.caption("Presence alone does not establish validity or rerun the corrective analysis. Pages using these files apply their own evidence checks.")
        with st.expander("Historical audit record"):
            st.json(req)
