"""Verified N23 evidence presentation; never substitute synthetic results."""
from pathlib import Path
import altair as alt
import streamlit as st
from app import evaluation_evidence as e
ROOT=Path(__file__).resolve().parents[1]

def render(compact=False):
    if "_n23_evaluation" not in st.session_state:
        try:
            st.session_state["_n23_evaluation"]=e.load_evaluation(ROOT)
        except (OSError,ValueError,KeyError,TypeError):
            st.info("N23 evidence unavailable or not verified. Restore the accepted local archive and reload evidence.")
            return
    result=st.session_state["_n23_evaluation"]
    m=result["metadata"]; t=result["tables"]
    st.subheader("Decision reasoning: specification conformance")
    a,b,c=st.columns(3)
    a.metric("Specification conformance",f'{m["metrics"]["scenario_exact_match"]:.0%}',help="47 synthetic scenarios whose expected outcomes were authored from the same rule specification; these cases measure software conformance. Human usefulness requires separate evaluation.")
    b.metric("Rule coverage",f'{int(t["rule_coverage"].covered.sum())}/15')
    c.metric("Real-data integration",f'{int(t["real_demonstrations"].passed.sum())}/{len(t["real_demonstrations"])}')
    st.caption(f'Accepted N23 run: {m["run_id"]} · {result["verified_files"]} files verified. Software conformance only; decision usefulness not demonstrated and human evaluation not conducted. Population-level rule behaviour: page 08.')
    if compact:
        return
    from app import views
    cols=st.columns(3)
    cols[0].metric("Conflict coverage",f'{int(t["conflicts"].covered.sum())}/10')
    cols[1].metric("Sensitivity agreement",f'{int(t["sensitivity"].passed.sum())}/58')
    cols[2].metric("Trace completeness",f'{m["metrics"]["trace_completeness"]:.0%}')
    tabs=st.tabs(["Rule coverage","Sensitivity","Scenario matrix","Real-data checks"])
    with tabs[0]:
        data=t["rule_coverage"]
        views.chart(alt.Chart(data).mark_bar(color="#005EB8").encode(x=alt.X("rule_id:N",title="Rule"),
                    y=alt.Y("triggered:Q",title="Synthetic activations"),tooltip=list(data.columns)).properties(height=240))
        st.caption("Frequencies reflect the design of the synthetic scenarios.")
        views.table(t["conflicts"])
    with tabs[1]:
        s=t["sensitivity"].copy()
        cap=s.loc[s.family.eq("capacity")].copy()
        cap["level"]=cap.setting.map(lambda x:f"{x:.0%} nominal")
        views.chart(alt.Chart(cap).mark_line(interpolate="step-after",point=True).encode(x=alt.X("input:Q",title="Hypothetical monthly capacity"),
                    y=alt.Y("actual_rule:O",sort=["R11","R12","R13","R14"],title="Rule"),color="level:N",
                    tooltip=["input","level","actual_rule"]).properties(height=210))
        demand=s.loc[s.family.eq("demand")].copy()
        demand["active"]=demand.actual_rule.ne("R15")
        g=demand.groupby("setting",as_index=False).active.mean()
        views.chart(alt.Chart(g).mark_bar(color="#005EB8").encode(x=alt.X("setting:O",title="Demand tolerance (%)"),
                    y=alt.Y("active:Q",title="Share activating direction rule",axis=alt.Axis(format="%"),scale=alt.Scale(domain=[0,1])),tooltip=["setting",alt.Tooltip("active:Q",format=".0%")]).properties(height=200))
        w=s.loc[s.family.eq("width")].copy()
        w["active"]=w.actual_rule.eq("R05").astype(int)
        w["level"]=w.setting.map(lambda x:f"{x:.0%} nominal")
        views.chart(alt.Chart(w).mark_line(interpolate="step-after",point=True).encode(x=alt.X("input:Q",title="Relative width tolerance (%)"),
                    y=alt.Y("active:Q",title="R05 activates",axis=alt.Axis(values=[0,1])),color="level:N",tooltip=["input","level","active"]).properties(height=190))
    with tabs[2]:
        s=t["scenarios"]
        group=st.selectbox("Scenario group",["All"]+sorted(s.group.unique()),key="n23_group")
        selected=s if group=="All" else s.loc[s.group.eq(group)]
        views.table(selected[["scenario_id","description","expected_rules","actual_rules","passed"]])
        views.download_csv(selected,"n23_scenarios","n23_csv")
    with tabs[3]:
        views.table(t["real_demonstrations"].round(2))
        st.caption("Five integration demonstrations with hypothetical capacity equal to point forecast.")
    st.caption("Software conformance is not expert approval or operational effectiveness.")
