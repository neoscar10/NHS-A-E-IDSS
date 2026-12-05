"""V1.5 neural research pages; archived evidence only."""
from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st
from app import neural_evidence as ev
from app.ui_data import FEATURE_LABELS

ROOT=Path(__file__).resolve().parents[1]
LABELS={"E01":"Latest published attendance","E01c":"Calendar-adjusted 3-month average","E02":"Core Gradient Boosting (post-selection)",
        "E03":"Raw-feature Gradient Boosting","E05":"Validation-selected hybrid Gradient Boosting",
        "mlp":"Direct MLP","deep_mlp":"Direct DNN","lstm":"Direct LSTM",
        "direct_mlp":"Direct MLP","direct_deep_mlp":"Direct DNN","direct_lstm":"Direct LSTM",
        "residual_mlp":"Residual MLP","residual_deep_mlp":"Residual DNN","residual_lstm":"Residual LSTM"}
METHODS={"absolute":"Fixed absolute","relative_baseline":"Demand-scaled"}
def label(v): return LABELS.get(v,v)
def chart(c): st.altair_chart(c.configure_axis(labelLimit=320,labelOverlap=False).configure_view(stroke=None),use_container_width=True)
def table(df):
    st.dataframe(df.round(4),hide_index=True,use_container_width=True,column_config={c:st.column_config.Column(c.replace("_"," ").capitalize(),width="small" if pd.api.types.is_numeric_dtype(df[c]) else None) for c in df.columns})
def download(df,name): st.download_button("Download "+name,df.to_csv(index=False).encode(),name+".csv","text/csv",key="v15_dl_"+name)
def show_source(b):
    st.caption(f'Run: {b["run"]} · metadata SHA-256: {b["metadata_sha256"]}')
def select(stage,partition,key):
    names=ev.candidates(ROOT,stage,partition)
    if not names:
        st.info("Archived neural evidence unavailable. Run the relevant notebook in this repository or restore its original output directory, including metadata.json.")
        return None
    return st.selectbox("Evidence run (newest timestamp first)",names,key=key)
def unavailable(exc):
    st.warning("Neural research evidence could not be verified. No numerical results are displayed for this selection.")
    with st.expander("Technical details"):
        st.code(f"{type(exc).__name__}: {exc}")
def bar(df,x,y):
    chart(alt.Chart(df).mark_bar(color="#005EB8").encode(x=alt.X(x+":Q",title={"mae":"MAE (attendances)","mean_abs":"Mean |Integrated Gradients| (attendances)","brier":"Brier score (lower is better)"}.get(x,x.replace("_"," "))),
          y=alt.Y(y+":N",sort="x" if x in ("mae","brier") else "-x",title=None),tooltip=[y,alt.Tooltip(x+":Q",format=",.2f")]).properties(height=max(200,len(df)*27)))
def feature_label(name):
    if name.startswith("sequence_origin_lag_"):
        n=int(name.rsplit("_",1)[1]); return "Sequence · latest published" if n==0 else f"Sequence · {n} month lag"
    return FEATURE_LABELS.get(name,name)

def research_notice():
    st.caption("Archived research only · 2025 informed model design · 2026 is not an untouched holdout · no live neural inference or automatic recommendations.")

def forecasting():
    st.header("09 · Neural forecasting laboratory")
    research_notice()
    with st.expander("Architectures and temporal protocol",expanded=False):
        st.markdown("**MLP:** one hidden layer (32). **DNN:** 64 → 32 → 16. **LSTM:** 12 observed months, 16 recurrent units plus 13 tabular features. All use MAE loss, AdamW, 60 epochs and training-fold-only standardisation.")
        st.markdown("**Direct:** predict count. **Residual:** predict actual minus E01c, then add the correction to E01c and clip at zero. E01c uses the latest three published monthly daily rates × target-month days.")
        st.markdown("Training uses only labels available through T−2. Validation: Jan–Dec 2025. Retrospective: Jan–Sep 2026. Seed 42 is primary; 43 and 44 assess sensitivity to initialisation.")
    stage=st.radio("Experiment",["N26 · Direct networks","N27/N28 · Direct versus residual"],index=1,key="v15_stage")
    partition=st.radio("Evaluation period",["validation","test"],format_func=lambda x:"2025 validation" if x=="validation" else "2026 retrospective",horizontal=True,key="v15_partition")
    kind="N26" if stage.startswith("N26") else "N27"
    run=select(kind,partition,"v15_forecast_run_"+kind+partition)
    if not run:return
    try: b=ev.load_forecasts(ROOT,kind,run,partition)
    except (OSError,ValueError,KeyError,TypeError,AssertionError,IndexError) as exc:
        unavailable(exc);return
    t=b["tables"];show_source(b)
    comparison=None
    if kind=="N27" and partition=="test":
        try: comparison=ev.load_comparison(ROOT,b)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            st.info("Matched N18 comparison unavailable. Neural-only metrics remain visible.")
            st.caption(str(exc))
    tabs=st.tabs(["Model performance","Monthly errors","Training curves","Seed stability and paired tests","Forecast decomposition"])
    with tabs[0]:
        m=(comparison["tables"]["matched_metrics"] if comparison else t["metrics"]).copy()
        m["Model"]=m.model.map(label)
        st.write("**Primary seed 42: matched provider-month evaluation**")
        st.caption("MAE is average absolute forecast error in attendances; WAPE is total absolute error relative to total actual attendance. See page 01 for the all-model comparison and mean across seeds.")
        bar(m,"mae","Model")
        table(m);download(m,"neural_metrics")
        if comparison: show_source(comparison)
        st.caption("E02's 2026 performance is post-selection. Residual LSTM led the 2025 validation among the residual architectures on mean MAE; residual MLP led the three-seed 2026 retrospective comparison. Model selection remains an open research question.")
    with tabs[1]:
        m=t["monthly_metrics"].copy();m["Model"]=m.model.map(label)
        chart(alt.Chart(m).mark_line(point=True).encode(x=alt.X("target_period:O",title="Target month",axis=alt.Axis(labelAngle=0,labelExpr="substring(datum.label,0,7)")),
              y=alt.Y("mae:Q",title="MAE (attendances)"),color="Model:N",tooltip=["target_period","Model","mae"]).properties(height=340))
        table(m)
    with tabs[2]:
        c=t["training_curves"].copy()
        if "seed" in c:c=c.loc[c.seed.eq(42)]
        c=c.groupby(["model","epoch"],as_index=False).scaled_train_mae.mean()
        c["Model"]=c.model.map(label)
        chart(alt.Chart(c).mark_line().encode(x="epoch:Q",y=alt.Y("scaled_train_mae:Q",title="Mean scaled training MAE"),color="Model:N",tooltip=["epoch","Model","scaled_train_mae"]).properties(height=320))
        st.caption("Mean across folds; scaled targets differ between direct and residual models. Training loss alone does not establish generalisation.")
    with tabs[3]:
        if kind=="N26": st.info("N26 used only seed 42. Use N27/N28 for seed sensitivity.")
        else:
            s=t["seed_metrics"].copy()
            table(s)
            table(s.groupby("model").mae.agg(["mean","std","min","max"]).reset_index())
            p=t["paired_provider_bootstrap"]
            table(p);download(p,"neural_paired_baseline")
            if comparison:
                st.write("**Matched HGB paired comparisons**");table(comparison["tables"]["paired_comparisons"])
            st.caption("Paired provider-block bootstrap; negative MAE difference favours candidate. Seed 42 only; shared temporal shocks and multiple comparisons limit inference.")
    with tabs[4]:
        p=t["predictions"]
        if kind=="N26": st.info("Residual decomposition is available in N27/N28.")
        else:
            p=p.loc[p.seed.eq(42)&p.model.str.startswith("residual_")]
            model=st.selectbox("Residual model",sorted(p.model.unique()),format_func=label,key="v15_decomp_model")
            p=p.loc[p.model.eq(model)]
            provider=st.selectbox("Provider",sorted(p.org_code.unique()),key="v15_decomp_provider")
            p=p.loc[p.org_code.eq(provider)].sort_values("target_period")
            month=st.selectbox("Target month",p.target_period.tolist(),key="v15_decomp_month")
            r=p.loc[p.target_period.eq(month)].iloc[0]
            cols=st.columns(3)
            for col,k,title in zip(cols,["baseline","correction","prediction"],["E01c baseline","Neural correction","Final forecast"]): col.metric(title,f"{r[k]:,.1f}")
            st.caption(f"Origin {r.origin_period} · decision {r.decision_date} · non-negative clipping applied where required.")
            show=st.checkbox("Show retrospective observed outcomes",key="v15_decomp_actual")
            columns=["target_period","baseline","correction","prediction"]+(["actual"] if show else [])
            table(p[columns]);download(p[columns],"neural_provider_forecasts")

def reliability_bundle(key):
    run=select("N29",None,key)
    if not run:return None
    try:b=ev.load_reliability(ROOT,run)
    except (OSError,ValueError,KeyError,TypeError,AssertionError,IndexError) as exc:
        unavailable(exc);return None
    show_source(b);return b

def explainability():
    st.header("10 · Neural explainability")
    research_notice()
    st.write("Integrated Gradients explains the unclipped neural correction relative to a zero-standardised input (training mean). The attributions describe model behaviour.")
    b=reliability_bundle("v15_ig_run")
    if not b:return
    t=b["tables"];model=st.radio("Model",["residual_lstm","residual_mlp"],format_func=label,horizontal=True,key="v15_ig_model")
    g=t["attribution_summary"].loc[lambda d:d.model.eq(model)]
    g=g.assign(Feature=g.input.map(feature_label))
    top=st.checkbox("Show all input attributions",key="v161_all_ig")
    view=g.sort_values("mean_abs",ascending=False)
    bar(view if top else view.head(12),"mean_abs","Feature")
    st.table((view if top else view.head(12))[["Feature","mean_abs","mean_signed"]].round(2).reset_index(drop=True).rename(columns={"mean_abs":"Mean absolute","mean_signed":"Mean signed"}))
    download(g,"neural_global_attributions")
    a=t["attributions"].loc[lambda d:d.model.eq(model)]
    provider=st.selectbox("Provider",sorted(a.org_code.unique()),key="v15_ig_provider")
    a=a.loc[a.org_code.eq(provider)]
    month=st.selectbox("Target month",sorted(a.target_period.unique()),key="v15_ig_month")
    a=a.loc[a.target_period.eq(month)].copy()
    r=a.iloc[0]
    c=st.columns(3)
    c[0].metric("Training-mean reference correction",f'{r.reference_correction:,.2f}')
    c[1].metric("Replayed correction",f'{r.replayed_correction:,.2f}')
    c[2].metric("Numerical completeness error",f'{r.completeness_error:,.2f}')
    a["Feature"]=a.input.map(feature_label)
    a["direction"]=a.attribution.map(lambda x:"Upward" if x>=0 else "Downward")
    chart(alt.Chart(a).mark_bar().encode(x=alt.X("attribution:Q",title="Signed contribution (attendances)"),y=alt.Y("Feature:N",sort="-x",title=None),
          color=alt.Color("direction:N",scale=alt.Scale(domain=["Upward","Downward"],range=["#005EB8","#ED8B00"])),tooltip=["Feature","attribution"]).properties(height=max(300,len(a)*25)))
    table(a[["Feature","attribution","direction"]]);download(a,"neural_local_attribution")
    st.write("**Replay and numerical completeness checks**");table(t["replay_checks"])
    st.caption("Overlapping sequence and tabular inputs can share attribution. Approximation errors are reported; no feature is a proven cause.")

def reliability():
    st.header("11 · Neural uncertainty and reliability")
    research_notice()
    b=reliability_bundle("v15_rel_run")
    if not b:return
    t=b["tables"]
    st.caption("Calibration: Jan–Nov 2025, respecting the T−2 publication cutoff. Empirical coverage is not guaranteed future coverage.")
    level=st.radio("Nominal interval",[.8,.95],format_func=lambda x:f"{x:.0%}",horizontal=True,key="v15_rel_level")
    model=st.selectbox("Model",["residual_lstm","residual_mlp","E01c"],format_func=label,key="v15_rel_model")
    subset=lambda name:t[name].loc[lambda d:d.model.eq(model)&d.level.eq(level)].copy()
    overall=subset("overall")
    summary=overall.assign(Method=overall.method.map(METHODS))[["Method","rows","coverage_pct","mean_width","bias"]]
    st.table(summary.round(2).reset_index(drop=True).rename(columns={"rows":"Cases","coverage_pct":"Coverage (%)","mean_width":"Mean width","bias":"Bias"}))
    with st.expander("Full interval metrics"):
        table(overall)
    c=st.columns(2)
    for col,method in zip(c,["absolute","relative_baseline"]):
        r=overall.loc[overall.method.eq(method)].iloc[0]
        col.metric(METHODS[method]+" coverage",f"{r.coverage_pct:.2f}%")
        col.caption(f"Mean width {r.mean_width:,.0f} attendances · bias {r.bias:+,.1f}")
    st.caption("Judge coverage and width together; no retrospective winner is automatically adopted.")
    dim=st.radio("Reliability breakdown",["by_size","by_variability","by_month"],format_func=lambda x:{"by_size":"Demand size","by_variability":"Variability","by_month":"Target month"}[x],horizontal=True,key="v15_rel_dim")
    group={"by_size":"size_group","by_variability":"variability_group","by_month":"target_period"}[dim]
    d=subset(dim);d["Method"]=d.method.map(METHODS)
    base=alt.Chart(d).encode(x=alt.X(group+":O",title=group.replace("_"," ")),y=alt.Y("coverage_pct:Q",title="Empirical coverage (%)",scale=alt.Scale(domain=[0,100])),color="Method:N",tooltip=[group,"Method","coverage_pct","mean_width","bias","rows"])
    rule=alt.Chart(pd.DataFrame({"nominal":[100*level]})).mark_rule(strokeDash=[5,4],color="#768692").encode(y="nominal:Q")
    chart((base.mark_line(point=True)+rule).properties(height=310))
    st.table(d[[group,"Method","rows","coverage_pct","mean_width","bias"]].round(2).reset_index(drop=True).rename(columns={group:"Group / month","rows":"Cases","coverage_pct":"Coverage (%)","mean_width":"Mean width","bias":"Bias"}))
    with st.expander("Full breakdown metrics"):
        table(d)
    download(d,"neural_reliability_breakdown")
    st.caption("Size and variability groups were defined using calibration-period demand.")
    p=subset("interval_predictions")
    provider=st.selectbox("Provider",sorted(p.org_code.unique()),key="v15_rel_provider")
    p=p.loc[p.org_code.eq(provider)]
    method=st.radio("Interval method",list(METHODS),format_func=METHODS.get,horizontal=True,key="v15_rel_method")
    p=p.loc[p.method.eq(method)].copy()
    band=alt.Chart(p).mark_area(opacity=.18,color="#005EB8").encode(x=alt.X("target_period:T",title="Target month",axis=alt.Axis(format="%b %Y",tickCount={"interval":"month","step":1},labelAngle=0)),y=alt.Y("lower:Q",title="Attendances"),y2="upper:Q")
    line=alt.Chart(p).mark_line(point=True,color="#005EB8").encode(x="target_period:T",y="prediction:Q")
    show=st.checkbox("Show retrospective observed outcomes",key="v15_rel_actual")
    layers=band+line
    if show: layers+=alt.Chart(p).mark_point(color="#ED8B00",filled=True).encode(x="target_period:T",y="actual:Q")
    chart(layers.properties(height=300))
    cols=["target_period","prediction","lower","upper"]+(["actual","covered"] if show else [])
    st.table(p[cols].round(1).reset_index(drop=True));download(p[cols],"neural_provider_intervals")
