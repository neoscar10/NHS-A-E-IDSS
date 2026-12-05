"""V1.6: N30 interactive decision model and N31 retrospective evaluation."""
from dataclasses import asdict
import json
from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st
from app import neural_evidence as ev, decision_evidence as de, neural_panel as npanel
from src.models import expected_utility as eu

ROOT=Path(__file__).resolve().parents[1]
LABELS={**npanel.LABELS,"historical_event_rate":"Historical event frequency"}
def label(s):return LABELS.get(s,s)
def notice():
    st.caption("Research scenario only · not actual NHS capacity, costs or intervention effects · human review required · no action executed.")
def failed(exc):
    st.warning("Decision evidence unavailable or not verified. No evidence-derived result is displayed.")
    with st.expander("Technical details"):st.code(f"{type(exc).__name__}: {exc}")

def network(p,result,source):
    action={"routine_planning":"Routine planning","contingency_review":"Contingency review","tie":"Equal utility"}[result["preferred_action"]]
    svg=f'''<svg xmlns="http://www.w3.org/2000/svg" width="760" height="260" viewBox="0 0 760 260" role="img" aria-label="Influence diagram">
    <defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#526574"/></marker></defs>
    <g font-family="Arial,sans-serif" text-anchor="middle" font-size="15" fill="#003087">
    <rect x="15" y="22" width="210" height="68" rx="8" fill="#e6f0fa" stroke="#005eb8"/><text x="120" y="49">Available evidence</text><text x="120" y="71" font-size="12">{source}</text>
    <ellipse cx="503" cy="56" rx="140" ry="42" fill="#e2f2f0" stroke="#007f80"/><text x="503" y="47">Demand state (chance)</text><text x="503" y="68" font-size="13">Above: {p:.1%} · Within: {1-p:.1%}</text>
    <rect x="15" y="153" width="210" height="77" rx="3" fill="#e6f0fa" stroke="#005eb8"/><text x="120" y="177">Decision</text><text x="120" y="198" font-size="13">Routine / review</text><text x="120" y="217" font-size="12">Compare both actions</text>
    <path d="M503 126 L742 192 L503 258 L264 192Z" fill="#fff2dc" stroke="#a65e00"/><text x="503" y="174">Utility (hypothetical)</text><text x="503" y="194" font-size="13">Routine {result["eu_routine"]:.2f} · Review {result["eu_review"]:.2f}</text><text x="503" y="215" font-size="13">MEU: {action}</text></g>
    <g stroke="#526574" stroke-width="2" fill="none" marker-end="url(#a)"><path d="M225 56H360"/><path d="M120 90V150" stroke-dasharray="5 4"/><path d="M503 99V124"/><path d="M225 192H261"/></g></svg>'''
    st.image(svg,use_container_width=True)
    st.caption("Rectangle = decision; ellipse = chance; diamond = utility. Evidence is available before the decision; review is not assumed to change future demand.")

def utility():
    st.header("12 · Decision network and expected utility")
    notice()
    mode=st.radio("Probability source",["Illustrative assumption","Archived forecast residual scenarios"],horizontal=True,key="v16_mode")
    context={"source":mode}
    if mode=="Illustrative assumption":
        p=st.slider("Assumed probability of above-threshold demand (%)",0,100,40,key="v16_manual_p")/100
        source="User assumption"
    else:
        names=ev.candidates(ROOT,"N29")
        if not names:
            st.info("Archived neural evidence unavailable. Restore N29 and linked N27/N28 outputs.");return
        run=st.selectbox("N29 evidence run",names,key="v16_utility_run")
        try:b,v,t=de.linked_forecasts(ROOT,run)
        except (OSError,ValueError,KeyError,TypeError,AssertionError,IndexError) as exc:failed(exc);return
        model=st.selectbox("Forecast model",["residual_lstm","residual_mlp","E01c"],format_func=label,key="v16_utility_model")
        pred=t["tables"]["predictions"]
        pred=pred.loc[pred.model.eq(model)&pred.seed.eq(-1 if model=="E01c" else 42)].drop(columns="actual")
        provider=st.selectbox("Provider",sorted(pred.org_code.unique()),key="v16_utility_provider")
        pred=pred.loc[pred.org_code.eq(provider)]
        month=st.selectbox("Target month",sorted(pred.target_period.unique()),key="v16_utility_month")
        row=pred.loc[pred.target_period.eq(month)].iloc[0]
        st.metric("Archived forecast",f'{row.prediction:,.0f}')
        threshold=st.number_input("Hypothetical monthly demand threshold",min_value=1.0,value=27000.0,step=100.0,key="v16_threshold")
        if not st.checkbox("I confirm that this threshold is a hypothetical planning assumption",key="v16_threshold_confirm"):
            st.info("Confirm the scenario assumption to calculate probability and utility.");return
        try:
            residuals=eu.residual_pool(v["tables"]["predictions"],model)
            p=eu.empirical_probability(row.prediction,row.baseline,threshold,residuals)
            if pd.Timestamp(row.origin_period)<eu.CAL_END:raise ValueError("Calibration unavailable at origin")
        except (ValueError,KeyError) as exc:failed(exc);return
        context.update({"model":model,"provider":str(provider),"target":str(month),"origin":str(row.origin_period),"decision_date":str(row.decision_date),"prediction":float(row.prediction),"baseline":float(row.baseline),"hypothetical_threshold":threshold,"calibration_rows":len(residuals),"reliability_run":run,"reliability_metadata_sha256":b["metadata_sha256"],"validation_metadata_sha256":v["metadata_sha256"],"test_metadata_sha256":t["metadata_sha256"]})
        source="Historical residuals"
        st.caption(f"Jan–Nov 2025 signed baseline-scaled residual scenarios: {len(residuals):,}. Exploratory probability estimate. See page 13 for calibration.")
    st.subheader("Utility assumptions")
    st.caption("Dimensionless preferences; higher is better. Defaults represent hypothetical N30 preferences.")
    a,b=st.columns(2)
    r0=a.number_input("Routine · within threshold",value=0.,step=5.,key="v16_r0")
    r1=b.number_input("Routine · above threshold",value=-100.,step=5.,key="v16_r1")
    c0=a.number_input("Review · within threshold",value=-20.,step=5.,key="v16_c0")
    c1=b.number_input("Review · above threshold",value=-40.,step=5.,key="v16_c1")
    u=eu.Utilities(r0,r1,c0,c1)
    try:result=eu.evaluate(p,u);cross=eu.decision_threshold(u);s=eu.sensitivity(u)
    except ValueError as exc:failed(exc);return
    st.subheader("Interactive influence diagram")
    network(p,result,source)
    cols=st.columns(3)
    cols[0].metric("Above-threshold probability",f"{p:.2%}")
    cols[1].metric("EU · routine",f'{result["eu_routine"]:.2f}')
    cols[2].metric("EU · review",f'{result["eu_review"]:.2f}')
    st.write("**Preferred action under these assumptions:** "+{"routine_planning":"Routine planning","contingency_review":"Contingency review","tie":"Equal utility: human choice"}[result["preferred_action"]])
    st.subheader("Sensitivity analysis")
    long=s.melt(id_vars="p_above",value_vars=["eu_routine","eu_review"],var_name="action",value_name="utility")
    long["action"]=long.action.map({"eu_routine":"Routine planning","eu_review":"Contingency review"})
    line=alt.Chart(long).mark_line().encode(x=alt.X("p_above:Q",title="Probability above threshold",axis=alt.Axis(format="%",values=[0,.25,.5,.75,1]),scale=alt.Scale(domain=[0,1])),y=alt.Y("utility:Q",title="Expected utility (illustrative units)"),color="action:N",tooltip=["action",alt.Tooltip("p_above:Q",format=".1%"),alt.Tooltip("utility:Q",format=".2f")])
    marker=alt.Chart(pd.DataFrame({"p":[p]})).mark_rule(color="#526574",strokeDash=[4,3]).encode(x="p:Q")
    npanel.chart((line+marker).properties(height=300))
    if cross["p_equal"] is not None:st.write(f'Equal-utility probability: **{cross["p_equal"]:.2%}**.')
    else:st.write("All probabilities tie." if cross["status"]=="all_tie" else "No crossover within [0, 1].")
    with st.expander("Utility calculation and sensitivity table"):
        npanel.table(pd.DataFrame([eu.evaluate(q,u) for q in (.2,.4,.6,.8)]))
        st.latex(r"EU(a)=(1-p)U(a,\mathrm{within})+pU(a,\mathrm{above})")
    st.caption("Page 07 rule engine unchanged. No automatic action or override; the reviewer reconciles advice.")
    export={**context,"utilities":asdict(u),**result,"decision_threshold":cross,"scope":"hypothetical advisory scenario"}
    st.download_button("Download scenario (JSON)",json.dumps(export,indent=2,allow_nan=False),"expected_utility_scenario.json","application/json")

def probability():
    st.header("13 · Probability reliability and decision evaluation")
    notice()
    names=de.runs(ROOT)
    if not names:
        st.info("N31 evidence unavailable. Run notebook 31 or restore its original output directory.");return
    run=st.selectbox("N31 evidence run",names,key="v16_probability_run")
    try:b=de.load_probability(ROOT,run)
    except (OSError,ValueError,KeyError,TypeError,AssertionError,IndexError) as exc:failed(exc);return
    st.caption(f'Run {run} · metadata SHA-256: {b["metadata_sha256"]}')
    st.caption("Frozen Jan–Nov 2025 calibration; Jan–Sep 2026 retrospective. Primary threshold = E01c, ±5% sensitivity. All thresholds represent hypothetical demand scenarios.")
    ratio=st.radio("Threshold relative to calendar baseline",[1.,.95,1.05],format_func=lambda v:f"{v:.0%}"+(" (primary)" if v==1 else ""),horizontal=True,key="v16_probability_ratio")
    t=b["tables"]
    subset=lambda name:t[name].loc[lambda d:d.ratio.eq(ratio)].assign(Model=lambda d:d.model.map(label))
    m=subset("probability_metrics")
    tabs=st.tabs(["Probability accuracy","Calibration","Hypothetical utility","Monthly evaluation"])
    with tabs[0]:
        npanel.bar(m,"brier","Model")
        npanel.table(m[["Model","rows","events","event_rate","mean_probability","calibration_bias","brier","brier_skill"]])
        st.caption("Brier score is mean squared probability error (lower is better). Skill compares against the frozen historical event rate. Calibration bias is predicted minus observed event rate.")
        npanel.download(m,"decision_probability_metrics")
    with tabs[1]:
        bins=subset("reliability_bins")
        plotted=bins.loc[bins.rows.gt(0)]
        points=alt.Chart(plotted).mark_point(filled=True).encode(x=alt.X("mean_probability:Q",title="Mean predicted probability",axis=alt.Axis(format="%"),scale=alt.Scale(domain=[0,1])),y=alt.Y("event_rate:Q",title="Observed event frequency",axis=alt.Axis(format="%"),scale=alt.Scale(domain=[0,1])),color="Model:N",size=alt.Size("rows:Q",title="Cases"),tooltip=["Model","rows",alt.Tooltip("mean_probability:Q",format=".1%"),alt.Tooltip("event_rate:Q",format=".1%")])
        diagonal=alt.Chart(pd.DataFrame({"x":[0,1],"y":[0,1]})).mark_line(color="#526574",strokeDash=[4,3]).encode(x="x:Q",y="y:Q")
        npanel.chart((points+diagonal).properties(height=320))
        npanel.table(bins[["Model","lower","upper","rows","mean_probability","event_rate"]])
        st.caption("Empty bins retained; small bins and temporal dependence limit interpretation. No 2026 recalibration.")
    with tabs[2]:
        q=subset("hypothetical_policy_metrics")
        st.write("**Fixed illustrative N30 utility matrix**")
        npanel.table(pd.DataFrame([{"Action":"Routine planning","Within":0,"Above":-100},{"Action":"Contingency review","Within":-20,"Above":-40}]))
        long=q.melt(id_vars="Model",value_vars=["hypothetical_utility","always_routine","always_review"],var_name="Strategy",value_name="Utility")
        npanel.chart(alt.Chart(long).mark_bar().encode(x=alt.X("Utility:Q",title="Mean hypothetical utility"),y=alt.Y("Model:N",title=None),yOffset="Strategy:N",color="Strategy:N",tooltip=["Model","Strategy","Utility"]).properties(height=300))
        npanel.table(q)
        st.caption("Accounting only: ties assigned routine; oracle regret uses known outcomes only for retrospective scoring. No actual intervention benefit or clinical effectiveness demonstrated.")
        npanel.download(q,"hypothetical_policy_metrics")
    with tabs[3]:
        monthly=subset("monthly_metrics")
        npanel.chart(alt.Chart(monthly).mark_line(point=True).encode(x=alt.X("target_period:O",title="Target month",axis=alt.Axis(labelAngle=0,labelExpr="substring(datum.label,0,7)")),y=alt.Y("brier:Q",title="Brier score"),color="Model:N",tooltip=["Model","target_period","brier"]).properties(height=300))
        npanel.table(monthly)
    st.caption("Earlier research examined the 2026 period, so these findings are retrospective. Probabilities and utilities cannot establish actual capacity or staffing requirements.")
