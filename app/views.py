"""Research-prototype pages. All chart values originate from verified N20 evidence."""
from pathlib import Path
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from app import ui_data as d

BLUE="#005EB8"
TEAL="#007F80"
NAVY="#003087"
GREY="#526574"
AMBER="#A65E00"
MODE_OPTIONS=list(d.MODE_LABELS)
EXPERIMENTS=list(d.EXPERIMENT_LABELS)
EXPERIMENT_COLOURS=["#526574","#005EB8","#007F80","#7649A1"]

def heading(number,title,subtitle):
    st.caption(f"RESEARCH PROTOTYPE  /  {number}")
    st.header(title)
    st.write(subtitle)


def chart(chart):
    styled=chart.configure_axis(labelFontSize=12,titleFontSize=12,labelLimit=320,gridColor="#E4EBF1").configure_view(stroke=None).configure_legend(labelFontSize=12,titleFontSize=12).configure_title(fontSize=15,anchor="start",color=NAVY)
    st.altair_chart(styled,use_container_width=True)


def download_csv(frame,name,key):
    st.download_button("Download table (CSV)",d.csv_bytes(frame),file_name=name+".csv",mime="text/csv",key=key)


def table(frame,columns=None):
    data=frame if columns is None else frame[columns]
    st.dataframe(data,hide_index=True,use_container_width=True,column_config={c:st.column_config.Column(c.replace("_"," ").capitalize()) for c in data.columns})


def model_select(key,options=None):
    options=options or EXPERIMENTS
    return st.selectbox("Forecasting configuration",options,index=options.index("E02") if "E02" in options else 0,
                        format_func=lambda e:d.EXPERIMENT_LABELS[e],key=key)


def choose_case(engine,prefix,models=None):
    c1,c2=st.columns(2)
    with c1:
        mode=st.selectbox("Evidence mode",MODE_OPTIONS,format_func=lambda x:d.MODE_LABELS[x],key=prefix+"_mode")
    months=d.available_months(engine,mode)
    if not months:
        st.info("No target months available for this mode.")
        return None
    with c2:
        target=st.selectbox("Target month",months,format_func=lambda x:pd.Timestamp(x).strftime("%B %Y"),
                            key=prefix+"_target_"+mode)
    providers=d.case_options(engine,mode,target)
    if not providers:
        st.warning("No eligible provider codes for this target. No forecast is shown.")
        return None
    a,b=st.columns(2)
    with a:
        provider=st.selectbox("Provider code",providers,key=prefix+"_provider_"+mode+"_"+target)
    with b:
        experiment=model_select(prefix+"_model",models)
    return mode,provider,target,experiment


def record_or_message(engine,selection,include_observed=False):
    mode,provider,target,experiment=selection
    with st.spinner("Loading verified forecast and explanation…"):
        record=d.get_record(engine,mode,provider,target,experiment,include_observed)
    if record["status"]!="available":
        st.warning(record["reason"])
        return None
    return record


def profile_panel(record):
    p=record["operational_profile"]
    a,b,c=st.columns(3)
    a.markdown("**Operational profile**")
    a.write(p["label"])
    b.metric("Centroid distance",d.safe_number(p["centroid_distance"],3))
    c.metric("Development distance P95",d.safe_number(p["development_distance_p95"],3))
    st.caption("Distance is in the frozen scaled feature space. P95 is a descriptive reference from the development population.")
    st.write(f"Nearest-centroid margin: **{d.safe_number(p['centroid_margin'],3)}**")
    if "elapsed_observed_state_months" in p:
        st.write(f"Observed elapsed residence: **{p['elapsed_observed_state_months']} months**")
        status="Previous origin unavailable" if not p["previous_state_known"] else ("Changed profile" if p["changed_from_previous"] else "Same profile")
        st.caption(status+" · no bridging of gaps")
    context=record["reliability_context"]
    if p["outside_development_envelope"]:
        st.warning(context["message"])
    else:
        st.info(context["message"])
    if context["historical_group"]:
        g=pd.DataFrame(context["historical_group"])
        g["nominal_level"]=g.nominal_level.map(lambda v:f"{v:.0%}")
        g["empirical_coverage"]=g.empirical_coverage.map(lambda v:f"{v:.2%}")
        g["mae"]=g.mae.round(2)
        st.caption("Retrospective reference group, Jan–Sep 2026 (not individual forecast probabilities)")
        table(g)


def metric_plot(data,metric="mae",title="Forecast error"):
    data=data.assign(display_model=data.experiment.map(d.EXPERIMENT_LABELS).fillna(data.experiment))
    label={"mae":"MAE (attendances)","rmse":"RMSE (attendances)","wape_pct":"WAPE (%)","mean_error":"Signed mean error (attendances)"}[metric]
    base=alt.Chart(data).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X(metric+":Q",title=label),
        y=alt.Y("display_model:N",sort="x",title=None),
        color=alt.Color("experiment:N",scale=alt.Scale(domain=EXPERIMENTS,range=EXPERIMENT_COLOURS),legend=None),
        tooltip=["display_model","rows","providers",alt.Tooltip(metric+":Q",format=",.2f")]
    ).properties(title=title,height=220)
    chart(base)


def _v14_benchmark():
    """2026 E01c MAE from the hash-verified V1.4 results, or None if unavailable."""
    try:
        from app import v14_evidence
        m=v14_evidence.load_stage(Path(__file__).resolve().parents[1],"benchmarks")["tables"]["metrics"]
        row=m.loc[m.split.eq("test")&m.experiment.eq("E01c")]
        return float(row.mae.iloc[0]) if len(row)==1 else None
    except (OSError,ValueError,KeyError):
        return None


def overview(engine):
    heading("01","Executive overview","Provider-level Type 1 A&E demand forecasting and operational profiling.")
    data=metrics=d.metrics(engine)
    baseline=data.loc[data.experiment.eq("E01")].iloc[0]
    primary=data.loc[data.experiment.eq("E02")].iloc[0]
    hybrid=data.loc[data.experiment.eq("E05")].iloc[0]
    raw=data.loc[data.experiment.eq("E03")].iloc[0]
    benchmark=_v14_benchmark()
    a,b,c,f=st.columns(4)
    a.metric("Scored provider-months",d.safe_number(primary.rows))
    b.metric("E05 MAE · validation-selected",d.safe_number(hybrid.mae,2),
             help="Chosen on 2025 validation before the N18 retrospective run. 2026 had been examined in earlier experiments, so this is not an untouched test.")
    c.metric("E02 MAE · retrospective default",d.safe_number(primary.mae,2),
             help="Made the prototype default after the 2026 comparison; its 2026 error is a post-selection figure.")
    f.metric("E01c MAE · calendar benchmark",d.safe_number(benchmark,2) if benchmark is not None else "N/A",
             help="Calendar-adjusted 3-month benchmark, introduced retrospectively in V1.4 (page 08).")
    st.caption("Matched retrospective population · January–September 2026 · E02's 2026 figures are post-selection; "
               "E01b/E01c were introduced after the N17/N18 results were known.")
    left,right=st.columns([3,2])
    with left:
        metric_plot(data,title="2026 retrospective error")
    with right:
        st.subheader("Research interpretation")
        if hybrid.mae>=raw.mae:
            st.write("The hybrid did not improve MAE over the raw-feature control in the retrospective period.")
        else:
            st.write("The hybrid had lower retrospective MAE than the raw-feature control.")
        if max(primary.mae,hybrid.mae,raw.mae)<baseline.mae:
            st.write("All supervised configurations had lower 2026 MAE than the latest-published benchmark (E01).")
        if benchmark is not None:
            st.write(f"Against the calendar-adjusted benchmark E01c (2026 MAE {benchmark:,.1f}) the supervised gain is smaller, "
                     "and on 2025 validation E01c had lower MAE than every locked ML configuration. See page 08.")
        st.write("E05 is the original validation-selected hybrid. E02 is a prototype default chosen after the 2026 "
                 "comparison and is not an independently validated replacement.")
        st.info("Clustering supplies complementary operational context. It does not establish clinical risk or staffing requirements.")
    st.subheader("Validation versus retrospective comparison")
    comparisons=data[["experiment","mae"]].merge(pd.DataFrame(engine.lock["configurations"])[["experiment","validation_mae"]],on="experiment")
    long=comparisons.melt(id_vars="experiment",value_vars=["validation_mae","mae"],var_name="period",value_name="MAE")
    long["period"]=long.period.map({"validation_mae":"2025 validation","mae":"2026 retrospective"})
    chart(alt.Chart(long).mark_bar().encode(x=alt.X("experiment:N",sort=EXPERIMENTS,title="Configuration"),
          xOffset="period:N",y=alt.Y("MAE:Q",title="MAE (attendances)"),color=alt.Color("period:N",scale=alt.Scale(range=[GREY,BLUE])),
          tooltip=["experiment","period",alt.Tooltip("MAE:Q",format=",.2f")]).properties(height=300))
    st.caption("The periods contain different populations and months, so compare errors descriptively.")
    table(data[["experiment","mae","rmse","wape_pct","rows","providers"]].round(3))
    st.subheader("Neural and decision research")
    from app import neural_evidence as ne
    root=Path(__file__).resolve().parents[1]
    runs=ne.candidates(root,"N27","test")
    if runs:
        try:
            b=ne.load_forecasts(root,"N27",runs[0],"test")
            m=b["tables"]["metrics"].set_index("model")
            a,c=st.columns(2)
            a.metric("Residual LSTM · primary seed MAE",f'{m.loc["residual_lstm","mae"]:.2f}')
            c.metric("Residual MLP · primary seed MAE",f'{m.loc["residual_mlp","mae"]:.2f}')
            st.caption("2026 retrospective only · residual LSTM selected on 2025; no operational default change. See pages 09–11.")
        except (OSError,ValueError,KeyError,TypeError):st.info("Neural summary evidence unavailable or not verified.")
    else:st.info("Neural summary evidence unavailable; restore N28 outputs.")
    st.write("Pages 12–13 compare hypothetical planning actions using expected utility and assess probability reliability. They do not replace the rule engine.")
    from app import evaluation_panel
    evaluation_panel.render(compact=True)


def forecasting(engine):
    heading("02","Demand forecasting","Inspect provider-level monthly attendance forecasts and fixed empirical prediction intervals.")
    selection=choose_case(engine,"forecast")
    if selection is None:
        return
    mode,provider,target,experiment=selection
    actual=st.checkbox("Show observed attendance (retrospective only)",value=False,key="forecast_actual") if mode=="retrospective" else False
    if mode=="snapshot":
        st.info("October/November 2026 are unlabelled in the frozen snapshot. These forecasts use the frozen historical snapshot.")
    r=record_or_message(engine,selection,actual)
    if r is None:
        return
    ints=r["prediction_intervals"]
    a,b,c=st.columns(3)
    a.metric("Predicted attendances",d.safe_number(r["prediction"]))
    b.markdown("**80% nominal interval**")
    b.write(f'{d.safe_number(ints[0]["lower"])} – {d.safe_number(ints[0]["upper"])}')
    c.markdown("**95% nominal interval**")
    c.write(f'{d.safe_number(ints[1]["lower"])} – {d.safe_number(ints[1]["upper"])}')
    st.caption(f'Latest report: {r["origin_period"]} · Decision date: {r["decision_date"]} · Target: {r["target_period"]}')
    if actual:
        outcome=r["retrospective_outcome"]
        x,y=st.columns(2)
        x.metric("Observed attendance",d.safe_number(outcome["observed"]))
        y.metric("Absolute error",d.safe_number(outcome["absolute_error"],2))
    if mode=="retrospective":
        data=d.provider_intervals(engine,provider,experiment,actual)
    else:
        data=pd.DataFrame([{"target_period":pd.Timestamp(target),"level":i["nominal_level"],"lower":i["lower"],
                             "upper":i["upper"],"prediction":r["prediction"]} for i in ints])
    data["level_label"]=data.level.map(lambda v:f"{v:.0%} nominal")
    data["month_key"]=pd.to_datetime(data.target_period).dt.strftime("%Y-%m")
    data["selected"]=data.month_key.eq(target[:7])
    # Ranges and points do not imply observed continuity over unscored months.
    bands=alt.Chart(data).mark_rule(strokeWidth=6,opacity=.45).encode(
        x=alt.X("month_key:O",sort="ascending",title="Target month",axis=alt.Axis(labelAngle=-35)),
        y=alt.Y("lower:Q",title="Type 1 attendances",scale=alt.Scale(zero=False)),y2="upper:Q",
        color=alt.Color("level_label:N",scale=alt.Scale(domain=["80% nominal","95% nominal"],range=[TEAL,GREY])),
        tooltip=[alt.Tooltip("target_period:T",format="%b %Y"),"level_label",
                 alt.Tooltip("lower:Q",format=",.1f"),alt.Tooltip("upper:Q",format=",.1f")])
    point_data=data.loc[data.level.eq(.8)]
    points=alt.Chart(point_data).mark_point(filled=True,size=90,color=BLUE).encode(
        x=alt.X("month_key:O",sort="ascending"),y="prediction:Q",size=alt.condition("datum.selected",alt.value(180),alt.value(65)),tooltip=[alt.Tooltip("target_period:T",format="%b %Y"),alt.Tooltip("prediction:Q",format=",.1f")])
    layered=bands+points
    if actual:
        layered+=alt.Chart(point_data).mark_point(shape="cross",size=110,color=AMBER).encode(
            x=alt.X("month_key:O",sort="ascending"),y=d.TARGET+":Q",tooltip=[alt.Tooltip(d.TARGET+":Q",title="Observed",format=",.0f")])
        st.caption("Blue dot = forecast; amber cross = observed attendance.")
    else:
        st.caption("Blue dot = forecast. Actual outcomes are not shown.")
    chart(layered.properties(height=320))
    st.caption("Larger blue point identifies the selected month. Unscored months are not interpolated.")
    st.caption("Intervals use the fixed Jan–Nov 2025 residual pool. Nominal coverage is not guaranteed.")
    profile_panel(r)
    if "training_context" in r:
        with st.expander("Snapshot training context"):
            st.json(r["training_context"])
    st.download_button("Download forecast record (JSON)",d.json_record(r),file_name=f"{provider}_{target}_{experiment}.json",mime="application/json",key="forecast_json")


def operational(engine):
    heading("03","Operational intelligence","Which providers have relatively stable or more variable demand, and how do their reporting profiles change over time?")
    p=engine.evidence["test"]
    population=p.loc[p.experiment.eq("E02")].copy()
    population["profile"]=population.cluster_variable.map(d.PROFILE_LABELS)
    st.caption("2026 retrospective scored provider-months only. Unscored origins are not included in the prevalence denominator.")
    counts=population.groupby("profile",as_index=False).agg(rows=("org_code","size"),providers=("org_code","nunique"))
    table(counts)
    months=population.groupby(["target_period","profile"],as_index=False).size()
    months["month_key"]=months.target_period.dt.strftime("%Y-%m")
    chart(alt.Chart(months).mark_bar().encode(x=alt.X("month_key:O",sort="ascending",title="Target month"),
          y=alt.Y("size:Q",title="Scored provider-months"),color=alt.Color("profile:N",scale=alt.Scale(domain=list(d.PROFILE_LABELS.values()),range=[BLUE,TEAL])),
          tooltip=[alt.Tooltip("target_period:T",format="%b %Y"),"profile","size"]).properties(height=250))
    st.subheader("Provider operational trajectory")
    providers=sorted(population.org_code.unique())
    if not providers:
        st.info("No scored providers.")
        return
    code=st.selectbox("Provider code",providers,key="operations_provider")
    trajectory=d.trajectory(engine,code)
    trajectory["row_label"]="Profile"
    tile=alt.Chart(trajectory).mark_rect(stroke="white",strokeWidth=2).encode(
        x=alt.X("month_label:O",sort=["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep"],title="Target month"),
        y=alt.Y("row_label:N",axis=None),color=alt.Color("profile:N",scale=alt.Scale(domain=["Relatively stable","Higher variability","Not scored"],range=[BLUE,TEAL,"#D9E1E7"])),
        tooltip=["month_label","profile","cluster_distance","cluster_margin"]).properties(height=42)
    chart(tile)
    st.caption("Not scored means the retrospective evidence has no scored row; it does not imply provider closure or zero attendances. Transitions require adjacent scored months.")
    a,b,c=st.columns(3)
    a.metric("Observed state changes",int(trajectory.transition.sum()))
    b.metric("Scored months",int(trajectory.cluster_variable.notna().sum()))
    c.metric("Unscored months",int(trajectory.cluster_variable.isna().sum()))
    table(trajectory[["month_label","profile","transition","cluster_distance","cluster_margin","cluster_outside_envelope"]].round(4))
    chosen=st.selectbox("Inspect assigned target month",population.loc[population.org_code.eq(code),"target_period"].sort_values().dt.strftime("%Y-%m-%d").tolist(),
                        format_func=lambda x:pd.Timestamp(x).strftime("%B %Y"),key="operations_target")
    r=record_or_message(engine,("retrospective",code,chosen,"E02"))
    if r:
        profile_panel(r)
    st.subheader("Snapshot operational profile")
    st.caption("For an unlabelled origin, use Demand forecasting and select Snapshot mode to inspect elapsed residence and previous-state availability.")


def explainability(engine):
    heading("04","Explainable AI","Which historical features influence the Gradient Boosting forecast, and by how many attendances? Neural explanations are available on page 10 and in the neural forecast workspace.")
    experiment=model_select("global_model",["E02","E03","E05"])
    segment=st.selectbox("Retrospective profile filter",["All scored observations","Relatively stable","Higher variability"],key="shap_segment")
    if segment=="All scored observations":
        importance=d.feature_importance(engine)
    else:
        importance=d.feature_importance(engine,("cluster_variable",))
        cluster=0 if segment=="Relatively stable" else 1
        importance=importance.loc[importance.cluster_variable.eq(cluster)]
    importance=importance.loc[importance.experiment.eq(experiment)].copy()
    if importance.empty:
        st.info("No archived SHAP observations in this selection.")
    else:
        importance["display_feature"]=importance.feature.map(d.FEATURE_LABELS).fillna(importance.feature)
        top=importance.nlargest(12,"mean_abs_shap")
        chart(alt.Chart(top).mark_bar(color=BLUE).encode(x=alt.X("mean_abs_shap:Q",title="Mean |SHAP| (attendances)"),
              y=alt.Y("display_feature:N",sort="-x",title=None,axis=alt.Axis(labelOverlap=False,labelLimit=320)),
              tooltip=["feature","rows","providers",alt.Tooltip("mean_abs_shap:Q",format=",.2f")]).properties(height=max(320,len(top)*30)))
        st.caption(f"Retrospective sample: {int(top.rows.iloc[0]):,} explained provider-months across {int(top.providers.iloc[0])} provider codes per feature.")
        with st.expander("Full global attribution table"):
            table(importance.rename(columns={"display_feature":"Feature","mean_abs_shap":"Mean |SHAP| (attendances)",
                  "rows":"Provider-months","providers":"Provider codes"}).drop(columns=["feature"],errors="ignore").round(2))
            download_csv(importance,"global_shap","global_shap_csv")
    st.write("Mean absolute SHAP measures the magnitude of model attribution. Causal effects and incremental predictive benefit require separate evaluation. Correlated features can redistribute attribution.")
    st.divider()
    st.subheader("Individual forecast explanation")
    selection=choose_case(engine,"local",["E01","E02","E03","E05"])
    if selection is None:
        return
    r=record_or_message(engine,selection)
    if not r:
        return
    e=r["explanation"]
    if "contributions" not in e:
        st.info(e["formula"]+": statistical benchmark; no SHAP decomposition is required.")
        return
    contrib=pd.DataFrame(e["contributions"])
    contrib["display_feature"]=contrib.feature.map(d.FEATURE_LABELS).fillna(contrib.feature)
    contrib["direction"]=np.where(contrib.shap_value>=0,"Increases output","Decreases output")
    a,b,c=st.columns(3)
    a.metric("Expected value",d.safe_number(e["base_value"],2))
    b.metric("Raw forecast",d.safe_number(e["raw_prediction"],2))
    c.metric("Displayed forecast",d.safe_number(e["clipped_prediction"],2))
    st.caption(f'Expected value + contributions = raw forecast; clipping adjustment: {e["clipping_adjustment"]:,.2f}.')
    chart(alt.Chart(contrib).mark_bar().encode(x=alt.X("shap_value:Q",title="Signed contribution (attendances)"),
          y=alt.Y("display_feature:N",sort=alt.EncodingSortField(field="shap_value",op="sum",order="descending"),title=None,
                  axis=alt.Axis(labelOverlap=False,labelLimit=320)),
          color=alt.Color("direction:N",scale=alt.Scale(domain=["Increases output","Decreases output"],range=[BLUE,AMBER])),
          tooltip=["feature",alt.Tooltip("feature_value:Q",format=",.4f"),alt.Tooltip("shap_value:Q",format=",.2f")]).properties(height=max(300,len(contrib)*30)))
    st.subheader("Additive explanation: waterfall")
    waterfall=contrib.copy()
    waterfall["order"]=range(len(waterfall))
    waterfall["start"]=float(e["base_value"])+waterfall.shap_value.cumsum()-waterfall.shap_value
    waterfall["end"]=waterfall.start+waterfall.shap_value
    if e["clipping_adjustment"]!=0:
        waterfall=pd.concat([waterfall,pd.DataFrame([{"display_feature":"Clipping adjustment","order":len(waterfall),
           "start":e["raw_prediction"],"end":e["clipped_prediction"],"direction":"Clipping","shap_value":e["clipping_adjustment"]}])],ignore_index=True)
    chart(alt.Chart(waterfall).mark_bar().encode(
        y=alt.Y("display_feature:N",sort=alt.SortField("order",order="ascending"),title=None,axis=alt.Axis(labelLimit=320,labelOverlap=False)),
        x=alt.X("start:Q",title="Cumulative forecast (attendances)",scale=alt.Scale(zero=False)),x2="end:Q",
        color=alt.Color("direction:N",scale=alt.Scale(domain=["Increases output","Decreases output","Clipping"],range=[BLUE,AMBER,GREY])),
        tooltip=["display_feature",alt.Tooltip("start:Q",format=",.2f"),alt.Tooltip("end:Q",format=",.2f")]).properties(height=max(260,len(waterfall)*30)))
    st.caption("Starts from expected value; sequential contributions reconstruct the raw forecast. Display order is not causal.")
    table(contrib[["display_feature","feature_value","shap_value"]].rename(columns={"display_feature":"Feature",
          "feature_value":"Input value","shap_value":"Contribution (attendances)"}).round(2))
    st.caption("The expected value is the average forecast across all trusts, so large contributions from level features "
               "mostly describe trust size rather than month-to-month change.")


def evaluation(engine):
    heading("05","Reliability and evaluation","How accurate are the classical forecasts, and how often do actual attendances fall within their prediction ranges?")
    st.caption("January–September 2026 retrospective; this page evaluates the classical route. Page 01 compares all recorded model families; page 11 evaluates neural intervals.")
    st.write("MAE is mean absolute error in attendances per provider-month. WAPE expresses total absolute error as a percentage of total actual demand. RMSE gives greater weight to large errors. Coverage is the percentage of scored forecasts whose actual attendance falls within the interval.")
    metric=st.selectbox("Error metric",["mae","rmse","wape_pct","mean_error"],
                        format_func=lambda x:{"mae":"MAE","rmse":"RMSE","wape_pct":"WAPE (%)","mean_error":"Signed mean error"}[x],key="error_metric")
    overall=d.metrics(engine)
    metric_plot(overall,metric)
    monthly=d.metrics(engine,("target_period",))
    monthly["month_key"]=pd.to_datetime(monthly.target_period).dt.strftime("%Y-%m")
    monthly["display_model"]=monthly.experiment.map(d.EXPERIMENT_LABELS).fillna(monthly.experiment)
    chart(alt.Chart(monthly).mark_line(point=True).encode(x=alt.X("month_key:O",sort="ascending",title="Target month",axis=alt.Axis(labelAngle=-35)),
          y=alt.Y(metric+":Q",title=metric.replace("_"," ").upper()),color=alt.Color("display_model:N",title="Forecast model"),
          tooltip=["display_model",alt.Tooltip("target_period:T",format="%b %Y"),"rows",alt.Tooltip(metric+":Q",format=",.2f")]).properties(height=300))
    st.subheader("Error by frozen operational profile")
    clusters=d.metrics(engine,("cluster_variable",))
    clusters["profile"]=clusters.cluster_variable.map(d.PROFILE_LABELS)
    table(clusters[["experiment","profile","rows","providers","mae","rmse","wape_pct"]].round(3))
    st.caption("The minority profile has fewer observations. Counts are provider-months; provider codes may contribute to both profiles.")
    st.divider()
    st.subheader("Prediction interval reliability")
    x,y=st.columns(2)
    with x:
        level=st.selectbox("Nominal level",[.8,.95],format_func=lambda v:f"{v:.0%}",key="coverage_level")
    with y:
        breakdown=st.selectbox("Reliability breakdown",["Overall","By target month","By operational profile","By distance envelope"],key="coverage_group")
    groups={"Overall":(),"By target month":("target_period",),"By operational profile":("cluster_variable",),"By distance envelope":("cluster_outside_envelope",)}
    rel=d.reliability(engine,groups[breakdown])
    rel=rel.loc[rel.level.eq(level)].copy()
    if breakdown=="Overall":
        rel["group"]="All scored"
    elif breakdown=="By target month":
        rel["group"]=rel.target_period.dt.strftime("%b %Y")
    elif breakdown=="By operational profile":
        rel["group"]=rel.cluster_variable.map(d.PROFILE_LABELS)
    else:
        rel["group"]=rel.cluster_outside_envelope.map({0:"Inside envelope",1:"Outside envelope"})
    rel["coverage_pct"]=rel.coverage*100
    rel["display_model"]=rel.experiment.map(d.EXPERIMENT_LABELS).fillna(rel.experiment)
    if breakdown=="By target month":
        plot=alt.Chart(rel).mark_line(point=True).encode(x=alt.X("group:O",sort=rel.sort_values("target_period").group.drop_duplicates().tolist(),title="Target month"),
                y=alt.Y("coverage_pct:Q",title="Empirical coverage (%)",scale=alt.Scale(domain=[0,100])),
                color=alt.Color("display_model:N",title="Forecast model"),
                tooltip=["group","display_model","rows",alt.Tooltip("coverage_pct:Q",format=".2f")])
    else:
        plot=alt.Chart(rel).mark_bar().encode(x=alt.X("group:N",title=None),xOffset="experiment:N",
                y=alt.Y("coverage_pct:Q",title="Empirical coverage (%)",scale=alt.Scale(domain=[0,100])),
                color=alt.Color("display_model:N",title="Forecast model"),
                tooltip=["group","display_model","rows",alt.Tooltip("coverage_pct:Q",format=".2f")])
    ref=alt.Chart(pd.DataFrame({"nominal":[level*100]})).mark_rule(strokeDash=[5,4],color=GREY).encode(y="nominal:Q")
    chart((plot+ref).properties(height=300))
    shown=rel[["experiment","group","rows","providers","coverage_pct","mean_width","mean_interval_score","mae","bias"]].round(3)
    table(shown)
    download_csv(shown,"retrospective_reliability","reliability_csv")
    st.caption("Coverage must be interpreted with interval width and interval score (lower is better). No recalibration, risk threshold fitting or model reselection on these errors.")
    st.divider()
    from app import evaluation_panel
    evaluation_panel.render()


def governance(engine):
    heading("06","Methodology and governance","Where do the forecasts come from, how were they evaluated, and what evidence supports a planning decision?")
    st.subheader("Source and scope")
    st.write("Monthly aggregate provider-level Type 1 A&E attendances from NHS England, January 2022–September 2026 frozen reporting snapshot.")
    st.markdown("[NHS England: A&E attendances and emergency admissions](https://www.england.nhs.uk/statistics/statistical-work-areas/ae-waiting-times-and-activity/)")
    st.write("The prototype is independently developed for research and is not an official NHS product. It uses no patient-level data and does not prescribe staffing or clinical decisions.")
    st.subheader("Publication-aware forecasting")
    st.markdown("**Target month T → decision date at the end of T−1 → latest published report T−2.** Supervised training labels are restricted to T−2 or earlier. Clustering uses a frozen development transform fitted through September 2024. Calibration is fixed to January–November 2025.")
    st.write("2025 is model-development validation. January to September 2026 is a retrospective assessment period that informed earlier forecasting work. October and November 2026 are unlabelled in the frozen snapshot.")
    st.subheader("Research workflow")
    st.markdown("**Provider data → publication-aware features → supervised forecasts + frozen profiles → empirical intervals + SHAP → human review.**")
    st.subheader("Locked configurations")
    table(pd.DataFrame([{"experiment":s["experiment"],"role":s["role"],"model":s["model"],"features":len(s["features"]),"validation_mae":s["validation_mae"]} for s in engine.lock["configurations"]]).round(3))
    st.subheader("Limitations")
    from src.models.decision_support import LIMITATIONS
    for item in LIMITATIONS:
        st.write("• "+item)
    st.subheader("Verified source fingerprints")
    provenance=engine.evidence["provenance"]
    st.caption("Evidence identifiers and public dataset fingerprints support reproducibility. Local filesystem paths are not displayed.")
    table(pd.DataFrame([{"reference":k,"value":str(provenance[k])} for k in
           ["n17_run","n17_metadata_sha256","n18_run","n18_metadata_sha256","n19_run","n19_metadata_sha256","n15_model_sha256","lock_sha256"] if k in provenance]))
    st.metric("N19 evidence files verified",provenance["n19_verified_files"])
    st.subheader("Decision reasoning and governance")
    st.write("N21 declarative knowledge base → N22 deterministic inference → N23 specification conformance → N25 population-level behaviour → human review. The rules are not approved NHS operational policies. No observed target outcomes enter inference.")
    st.caption("N23 shows the engine implements its specification (software conformance). It does not demonstrate decision usefulness; no human evaluation has been conducted.")
    st.subheader("Neural and probabilistic decision research")
    st.write("N26–N29 compare direct and residual MLP/DNN/LSTM; training-fold scaling, seed 42 primary with 43/44 sensitivity, fixed Jan–Nov 2025 calibration. Integrated Gradients describes the unclipped correction relative to training-mean inputs; attribution is not causal.")
    st.write("N30–N31 compare routine planning and contingency review under hypothetical utilities using signed baseline-scaled residual scenarios. Brier score and reliability bins assess above-threshold probabilities retrospectively; utility accounting is not evidence of intervention effectiveness. Thresholds represent hypothetical planning assumptions.")
    st.subheader("Human review")
    st.write("Review unusual profiles, reporting changes, historical forecast error and interval limitations in context. Do not interpret cluster labels or SHAP values as causal clinical findings. Prospective and user acceptance testing remain required.")
