"""Integrated model comparison and archived neural decision workspace.

Uses committed fingerprinted aggregate tables and the existing N29/N30
verified forecast contracts. No fitting, refreezing or operational action.
"""
from pathlib import Path
import hashlib
import io
import json
from dataclasses import asdict

import altair as alt
import pandas as pd
import streamlit as st

from app import decision_evidence as de, neural_evidence as ne, neural_panel as npanel, views
from src.models import expected_utility as eu

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "E01": "Latest published attendance",
    "E01b": "Month-length adjusted baseline",
    "E01c": "Calendar-adjusted 3-month average",
    "E02": "Core Gradient Boosting",
    "E03": "Raw-feature Gradient Boosting",
    "E05": "Hybrid Gradient Boosting + clustering",
    "direct_mlp": "Direct MLP (feedforward)",
    "direct_deep_mlp": "Direct deep MLP",
    "direct_lstm": "Direct LSTM (recurrent)",
    "residual_mlp": "Residual MLP (feedforward)",
    "residual_deep_mlp": "Residual deep MLP",
    "residual_lstm": "Residual LSTM (recurrent)",
}
FEATURE_SETS = {"E02": "Core", "E03": "Raw operational features",
                "E04": "Cluster membership", "E05": "Cluster membership + distances",
                "E06": "Cluster transitions"}
ALGORITHMS = {"ridge": "Ridge regression", "random_forest": "Random Forest",
              "hist_gradient_boosting": "Gradient Boosting"}
ACTIONS = {"routine_planning": "Routine planning",
           "contingency_review": "Contingency review", "tie": "Equal utility (human choice)"}

def verified_csv(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        # Windows checkout may change line endings. Accept only bytes that
        # reproduce the exact recorded fingerprint, without editing evidence.
        lf = raw.replace(b"\r\n", b"\n")
        candidates = (lf, lf.replace(b"\n", b"\r\n"))
        raw = next((b for b in candidates if hashlib.sha256(b).hexdigest() == digest), None)
        if raw is None:
            raise ValueError(f"Fingerprint mismatch: {path.name}")
    return pd.read_csv(io.BytesIO(raw))

def comparison(repo, year, seed_mean=True):
    """Return matched period metrics; do not extrapolate absent results."""
    repo = Path(repo)
    root = repo / "results/research_summary"
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    def summary(name):
        return verified_csv(root / name, meta["files"][name]["sha256"])
    bench_root = repo / "results/v14/benchmarks"
    bm = json.loads((bench_root / "metadata.json").read_text(encoding="utf-8"))
    bench = verified_csv(bench_root / "metrics.csv", bm["sha256"]["metrics.csv"])
    split = "validation" if year == 2025 else "test"
    bench = bench.loc[bench.split.eq(split)]
    rows = []
    def add(key, name, family, g, seed_range=None):
        rows.append(dict(model=key, Model=name, Approach=family,
                         MAE=float(g.mae), WAPE=float(g.wape_pct),
                         Cases=int(g.rows), Seed_range=seed_range or "Not applicable"))
    for g in bench.itertuples():
        add(g.experiment, LABELS[g.experiment], "Statistical baseline", g)
    if year == 2025:
        classical = summary("validation_2025_supervised_metrics.csv")
        for g in classical.itertuples():
            if g.model == "seasonal_naive":
                add("seasonal_naive", "Same month last year", "Statistical baseline", g)
            elif g.experiment in FEATURE_SETS and g.model in ALGORITHMS:
                name = (LABELS[g.experiment] if g.model == "hist_gradient_boosting" and g.experiment in LABELS
                        else f"{ALGORITHMS[g.model]} ({FEATURE_SETS[g.experiment]})")
                add(g.experiment + " " + g.model, name,
                    "Hybrid ML" if g.experiment in ("E04","E05","E06") else "Classical ML", g)
        seeds = summary("validation_2025_neural_seed_metrics.csv")
    else:
        classical = summary("retrospective_2026_matched_metrics.csv")
        for g in classical.loc[classical.model.isin(["E02","E03","E05"])].itertuples():
            add(g.model, LABELS[g.model], "Hybrid ML" if g.model == "E05" else "Classical ML", g)
        seeds = summary("retrospective_2026_neural_seed_metrics.csv")
    for name, group in seeds.loc[seeds.model.str.startswith(("direct_","residual_"))].groupby("model"):
        if set(group.seed) != {42,43,44} or len(group) != 3 or group.rows.nunique() != 1:
            raise ValueError(f"Incomplete seed comparison: {name}")
        chosen = group if seed_mean else group.loc[group.seed.eq(42)]
        from types import SimpleNamespace
        g = SimpleNamespace(mae=chosen.mae.mean(), wape_pct=chosen.wape_pct.mean(), rows=group.rows.iloc[0])
        add(name, LABELS[name], "Neural network", g, f"{group.mae.min():,.1f}–{group.mae.max():,.1f}")
    result = pd.DataFrame(rows)
    expected = 1452 if year == 2025 else 1086
    if not result.Cases.eq(expected).all() or result.model.duplicated().any():
        raise ValueError("Unmatched comparison population")
    baseline = result.loc[result.model.eq("E01c")].iloc[0]
    if baseline.WAPE <= 0:
        raise ValueError("Invalid demand denominator")
    mean_actual = baseline.MAE * 100 / baseline.WAPE
    # WAPE uses the same actual-demand denominator across matched models.
    if not ((result.MAE * 100 / mean_actual - result.WAPE).abs() < .001).all():
        raise ValueError("Inconsistent WAPE denominator")
    return result.sort_values("MAE"), mean_actual

def overview():
    st.header("01 · Executive overview")
    st.write("How accurately can we forecast monthly Type 1 A&E attendance, and how can that evidence support operational planning?")
    year = st.radio("Evaluation period", [2025,2026], format_func=lambda y: "2025 validation" if y == 2025 else "2026 retrospective", horizontal=True, key="v17_period")
    seed_mean = st.radio("Neural evaluation", ["Mean of 3 seeds", "Primary seed 42"], horizontal=True, key="v17_seed") == "Mean of 3 seeds"
    try:
        frame, average = comparison(ROOT, year, seed_mean)
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as exc:
        st.error("The committed model comparison could not be verified.")
        st.caption(str(exc))
        return
    n = int(frame.Cases.iloc[0])
    a,b,c = st.columns(3)
    a.metric("Scored provider-months", f"{n:,}")
    b.metric("Providers in matched cohort", "121")
    c.metric("Mean actual monthly demand", f"{average:,.0f} attendances")
    st.caption(("January–December 2025" if year == 2025 else "January–September 2026") +
               " · Each model uses the same evaluated provider-month population within this period. "
               "Mean actual demand is calculated from the archived MAE and WAPE denominator.")
    st.markdown("**MAE:** average absolute forecast error in attendances per provider-month. "
                "**WAPE:** total absolute forecast error divided by total actual attendance, expressed as a percentage. Lower is better for both.")
    families = st.multiselect("Approaches to compare", list(frame.Approach.unique()), default=list(frame.Approach.unique()), key="v17_families")
    metric = st.radio("Error measure", ["MAE","WAPE"], format_func=lambda x: "Absolute error (attendances)" if x=="MAE" else "Relative error (%)", horizontal=True, key="v17_metric")
    data = frame.loc[frame.Approach.isin(families)].copy()
    if not data.empty:
        views.chart(alt.Chart(data).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X(metric+":Q", title="MAE (attendances)" if metric=="MAE" else "WAPE (%)", scale=alt.Scale(zero=True)),
            y=alt.Y("Model:N",sort="x",title=None),
            color=alt.Color("Approach:N",title="Method family"),
            tooltip=["Model","Approach",alt.Tooltip("MAE:Q",format=",.2f"),
                     alt.Tooltip("WAPE:Q",format=".2f"),"Cases","Seed_range"]
        ).properties(height=max(240, len(data)*30)))
        st.dataframe(data[["Model","Approach","MAE","WAPE","Cases","Seed_range"]].rename(
            columns={"MAE":"MAE (attendances)","WAPE":"WAPE (%)","Seed_range":"Neural seed MAE range"}).round(2),
            hide_index=True,use_container_width=True)
        st.download_button("Download comparison (CSV)",data.to_csv(index=False),"forecast_comparison.csv","text/csv",key="v17_comparison_dl")
    st.caption("Neural seed means summarise separate fits; they are not ensemble forecasts. "
               "2026 contains only matched archived configurations, so Ridge and Random Forest are shown in 2025, not invented for 2026. "
               "The 2026 period informed earlier design decisions; it is exploratory retrospective evidence.")
    st.subheader("From forecast evidence to planning")
    st.write("Residual neural models learn a correction to the calendar-adjusted baseline. Clustering describes operational profiles; "
             "its incremental forecasting value was not consistent across periods. Both neural and classical routes are available in "
             "Demand forecasting and Decision recommendations. Research and model selection remain open.")
    with st.expander("Technical identifiers"):
        st.dataframe(frame[["Model","model"]],hide_index=True,use_container_width=True)
    from app import evaluation_panel
    evaluation_panel.render(compact=True)

def neural_case(prefix, decision=False):
    """One verified provider/month/model selection drives all neural outputs."""
    st.header("07 · Neural decision recommendations" if decision else "02 · Neural demand forecasting")
    st.write("Choose a historical forecast from the neural research, inspect its demand estimate and model-specific uncertainty, "
             "and compare planning actions using the same forecast and calibration evidence.")
    names = ne.candidates(ROOT,"N29")
    if not names:
        st.info("Archived neural evidence unavailable. Restore N29 and its linked N27 validation and retrospective outputs.")
        return
    run = st.selectbox("Verified reliability evidence run",names,key=prefix+"_run")
    try:
        b,v,t = de.linked_forecasts(ROOT,run)
        model = st.selectbox("Forecast model",["residual_lstm","residual_mlp","E01c"],format_func=LABELS.get,key=prefix+"_model")
        pred = t["tables"]["predictions"]
        pred = pred.loc[pred.model.eq(model)&pred.seed.eq(-1 if model=="E01c" else 42)]
        provider = st.selectbox("Provider code",sorted(pred.org_code.unique()),key=prefix+"_provider")
        pred = pred.loc[pred.org_code.eq(provider)]
        month = st.selectbox("Target month",sorted(pred.target_period.unique()),format_func=lambda x:pd.Timestamp(x).strftime("%B %Y"),key=prefix+"_month")
        selected = pred.loc[pred.target_period.eq(month)]
        if len(selected)!=1:
            raise ValueError("Selected provider-month is not unique")
        row=selected.iloc[0]
        if pd.Timestamp(row.origin_period)<eu.CAL_END:
            raise ValueError("Calibration unavailable at forecast origin")
        ints=b["tables"]["interval_predictions"]
        ints=ints.loc[ints.model.eq(model)&ints.org_code.eq(provider)&pd.to_datetime(ints.target_period).eq(pd.Timestamp(month))]
        method=st.radio("Prediction interval method",["relative_baseline","absolute"],format_func=npanel.METHODS.get,horizontal=True,key=prefix+"_method")
        ints=ints.loc[ints.method.eq(method)].set_index("level")
        if len(ints)!=2 or set(ints.index)!={.8,.95}:
            raise ValueError("Matched prediction intervals unavailable")
        a,c,d=st.columns(3)
        a.metric("Predicted monthly attendances",f"{row.prediction:,.0f}")
        c.metric("80% nominal prediction range",f"{ints.loc[.8,'lower']:,.0f} – {ints.loc[.8,'upper']:,.0f}")
        d.metric("95% nominal prediction range",f"{ints.loc[.95,'lower']:,.0f} – {ints.loc[.95,'upper']:,.0f}")
        st.caption(f"Provider {provider} · latest available month {row.origin_period} · decision date {row.decision_date} · target {pd.Timestamp(month):%B %Y}. "
                   "Archived historical forecast; fixed seed 42 for neural models. Intervals calibrated on January–November 2025.")
        st.write(f"Calendar baseline: **{row.baseline:,.0f}** attendances; forecast correction: **{row.prediction-row.baseline:+,.0f}** attendances.")
        if st.checkbox("Show actual attendance for retrospective evaluation",key=prefix+"_actual"):
            a,c=st.columns(2)
            a.metric("Actual monthly attendances",f"{row.actual:,.0f}")
            c.metric("Absolute forecast error",f"{abs(row.actual-row.prediction):,.0f}")
        if model!="E01c":
            with st.expander("Why did the neural forecast change?"):
                attrs=b["tables"]["attributions"]
                attrs=attrs.loc[attrs.model.eq(model)&attrs.org_code.eq(provider)&pd.to_datetime(attrs.target_period).eq(pd.Timestamp(month))].copy()
                if attrs.empty:
                    raise ValueError("Matched attribution evidence unavailable")
                attrs["Feature"]=attrs.input.map(npanel.feature_label)
                attrs["Magnitude"]=attrs.attribution.abs()
                top=attrs.nlargest(10,"Magnitude")
                views.chart(alt.Chart(top).mark_bar().encode(x=alt.X("attribution:Q",title="Contribution to correction (attendances)"),
                             y=alt.Y("Feature:N",sort="-x",title=None),tooltip=["Feature","attribution"]).properties(height=280))
                st.caption("Integrated Gradients explains the unclipped correction relative to training-mean inputs; it describes model sensitivity, not causality.")
        if decision:
            st.subheader("Compare operational planning options")
            case_key=prefix+"_"+model+"_"+str(provider)+"_"+str(month)+"_"+run
            threshold=st.number_input("Assumed monthly demand threshold (attendances)",min_value=1.,value=float(max(1,round(row.baseline))),step=100.,key=case_key+"_threshold")
            st.caption("The threshold is a planning assumption, not a measured staffing capacity.")
            if st.checkbox("Use this threshold for the planning scenario",key=case_key+"_confirm"):
                residuals=eu.residual_pool(v["tables"]["predictions"],model)
                p=eu.empirical_probability(row.prediction,row.baseline,threshold,residuals)
                with st.expander("Planning preferences (illustrative utility scores)"):
                    a,c=st.columns(2)
                    u=eu.Utilities(a.number_input("Routine · within threshold",value=0.,key=prefix+"_u0"),
                                   c.number_input("Routine · above threshold",value=-100.,key=prefix+"_u1"),
                                   a.number_input("Review · within threshold",value=-20.,key=prefix+"_u2"),
                                   c.number_input("Review · above threshold",value=-40.,key=prefix+"_u3"))
                result=eu.evaluate(p,u)
                a,c,d=st.columns(3)
                a.metric("Probability demand exceeds threshold",f"{p:.1%}")
                c.metric("Routine planning utility",f"{result['eu_routine']:.2f}")
                d.metric("Contingency review utility",f"{result['eu_review']:.2f}")
                st.write("**Preferred action under these assumptions:** "+ACTIONS[result["preferred_action"]])
                st.caption(f"Probability uses {len(residuals):,} signed, baseline-scaled historical residuals from the selected model. "
                           "Utility scores are hypothetical preferences; higher is better. No HGB-specific rules or intervals are applied.")
                export={**result,"model":model,"provider":str(provider),"target":str(month),"forecast":float(row.prediction),
                        "threshold":threshold,"utilities":asdict(u),"reliability_run":run,
                        "reliability_sha256":b["metadata_sha256"],"validation_sha256":v["metadata_sha256"],
                        "test_sha256":t["metadata_sha256"],"scope":"historical advisory scenario"}
                st.download_button("Download decision evidence",json.dumps(export,indent=2,allow_nan=False),"neural_decision.json","application/json",key=prefix+"_download")
        else:
            st.caption("Use Decision recommendations to compare planning actions with these neural forecasts.")
        with st.expander("Evidence provenance"):
            st.write(f"N29 {run} · SHA-256 {b['metadata_sha256']}")
            st.write(f"Linked N27 test run: {t['run']} · SHA-256 {t['metadata_sha256']}")
    except (OSError,ValueError,KeyError,TypeError,AssertionError,IndexError) as exc:
        st.warning("The selected neural evidence could not be verified. An unsupported recommendation is not generated.")
        with st.expander("Technical details"):
            st.code(f"{type(exc).__name__}: {exc}")
