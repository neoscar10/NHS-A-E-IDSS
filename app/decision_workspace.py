"""N22 decision workspace with explicit planning assumptions and local review."""
from dataclasses import asdict
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import math
import altair as alt
import pandas as pd
import streamlit as st
from app import ui_data as d, views
from src.models.inference_engine import InferenceEngine
from src.models.scenario_engine import PlanningAssumptions

ROOT=Path(__file__).resolve().parents[1]
REVIEW_STATES=("Not reviewed","Accept","Modify","Reject","Defer")
PRIORITY={"P0":"Evidence blocked","P1":"Additional review","P2":"Planning consideration","P3":"Routine monitoring"}

def load_inference(repo,verified_engine):
    # Only the trusted session engine loaded by the application is used.
    instance=InferenceEngine(repo)
    instance._engine=verified_engine
    return instance

def optional_number(text):
    if not str(text).strip():
        return None
    try:
        value=float(text)
    except (ValueError,TypeError):
        raise ValueError("Enter a nonnegative number or leave blank.") from None
    if not math.isfinite(value) or value<0:
        raise ValueError("Enter a finite nonnegative number.")
    return value

def signature(result):
    return hashlib.sha256(json.dumps(result,sort_keys=True,allow_nan=False).encode()).hexdigest()

def review_export(result,assumptions,reviews):
    if set(reviews)!={r["action_id"] for r in result["recommendations"]}:
        raise ValueError("Review does not match recommendations")
    for item in reviews.values():
        if item["disposition"] not in REVIEW_STATES:
            raise ValueError("Invalid review disposition")
        if item["disposition"]=="Modify" and not item["notes"].strip():
            raise ValueError("Record the proposed modification before exporting.")
    return {"schema_version":"1.0.0","created_utc":datetime.now(timezone.utc).isoformat(),
            "purpose":"Human review of advisory research prototype; not a clinical decision or actual resource allocation.",
            "recommendation_sha256":signature(result),"assumptions":asdict(assumptions),
            "inference":result,"human_review":reviews,
            "all_reviewed":bool(reviews) and all(v["disposition"]!="Not reviewed" for v in reviews.values())}

def leaves(tree):
    if "children" in tree:
        return [item for child in tree["children"] for item in leaves(child)]
    def value(v):
        return "Unknown" if v is None else str(v)
    return [{"Fact":tree["fact"],"Value":value(tree["left_value"]),"Operator":tree["operator"],
             "Compared with":value(tree["right_value"]),"Truth":value(tree["truth"])}]

def scenario_plot(facts):
    p,l,u,c=(facts[k] for k in ("prediction","lower","upper","assumed_capacity"))
    if any(v is None for v in (p,l,u,c)):
        return
    base=pd.DataFrame([{"label":"Selected scenario","lower":l,"upper":u,"forecast":p,"capacity":c}])
    band=alt.Chart(base).mark_bar(color="#A9CDDF",size=28).encode(
        x=alt.X("lower:Q",title="Monthly Type 1 attendances",scale=alt.Scale(zero=False)),
        x2="upper:Q",y=alt.Y("label:N",axis=None),tooltip=["lower","upper"])
    dot=alt.Chart(base).mark_point(color="#003087",filled=True,size=160).encode(x="forecast:Q",y=alt.Y("label:N",axis=None),tooltip=["forecast"])
    line=alt.Chart(base).mark_rule(color="#A65E00",strokeDash=[5,3],strokeWidth=3).encode(x="capacity:Q",tooltip=["capacity"])
    views.chart((band+dot+line).properties(height=120))
    st.caption("Blue point: forecast · shaded bar: nominal interval · dashed line: hypothetical capacity.")

def render(engine):
    views.heading("07","Decision recommendations & scenario planning","Review evidence-informed actions, test explicit planning assumptions and record human judgement.")
    st.caption("Advisory workflow priorities are not NHS escalation levels. Capacity is a hypothetical monthly attendance-handling assumption.")
    choice=views.choose_case(engine,"decision")
    if choice is None:
        return
    mode,provider,target,experiment=choice
    case_key="|".join(choice)
    if st.session_state.get("_decision_case")!=case_key:
        st.session_state.pop("_decision_result",None)
        st.session_state.pop("_decision_comparison",None)
        # Assumptions and scope confirmations cannot carry over to a different case.
        for key in ("decision_level","decision_capacity_request","decision_capacity",
                    "decision_capacity_comparable","decision_width_request","decision_width",
                    "decision_demand_request","decision_reference","decision_reference_comparable",
                    "decision_tolerance"):
            st.session_state.pop(key,None)
        st.session_state["_decision_case"]=case_key
    with st.form("decision_assumptions"):
        st.subheader("Planning assumptions")
        st.caption("Blank means unknown. No threshold is an NHS default. Submit to replace the displayed scenario.")
        level=st.radio("Nominal prediction interval",[.8,.95],format_func=lambda v:f"{v:.0%}",horizontal=True,key="decision_level")
        left,right=st.columns(2)
        with left:
            cap_request=st.checkbox("Assess capacity scenario",key="decision_capacity_request")
            capacity=st.text_input("Hypothetical monthly attendance-handling capacity",key="decision_capacity")
            cap_comparable=st.checkbox("Confirm matching provider, month and attendance units",key="decision_capacity_comparable")
            width_request=st.checkbox("Assess interval width",key="decision_width_request")
            width=st.text_input("Acceptable relative interval width (%)",key="decision_width")
        with right:
            demand_request=st.checkbox("Assess historical demand change",key="decision_demand_request")
            ref=st.text_input("Comparable historical attendance reference",key="decision_reference")
            ref_comparable=st.checkbox("Confirm comparable historical reference",key="decision_reference_comparable")
            tolerance=st.text_input("Acceptable demand variation (%)",key="decision_tolerance")
            st.caption("Prefer the same provider and Type 1 target month in the preceding year. Reference is supplied by the reviewer.")
        submitted=st.form_submit_button("Generate recommendations",type="primary")
    if submitted:
        st.session_state.pop("_decision_result",None)
        st.session_state.pop("_decision_comparison",None)
        try:
            a=PlanningAssumptions(selected_level=level,capacity_review_requested=cap_request,
              assumed_capacity=optional_number(capacity) if cap_request else None,
              capacity_comparable=cap_comparable if cap_request else None,
              width_review_requested=width_request,width_tolerance_pct=optional_number(width) if width_request else None,
              demand_review_requested=demand_request,historical_reference=optional_number(ref) if demand_request else None,
              reference_comparable=ref_comparable if demand_request else None,
              demand_tolerance_pct=optional_number(tolerance) if demand_request else None)
            with st.spinner("Evaluating verified forecast and N21 rules…"):
                if "_inference_engine" not in st.session_state:
                    st.session_state["_inference_engine"]=load_inference(ROOT,engine)
                result=st.session_state["_inference_engine"].recommend(provider,target,experiment,mode,a)
            st.session_state["_decision_result"]=(a,result)
            st.session_state["_review_generation"]=st.session_state.get("_review_generation",0)+1
        except (ValueError,TypeError,OSError,KeyError,AssertionError) as exc:
            st.error("Unable to evaluate this scenario. "+str(exc) if isinstance(exc,ValueError) else "Unable to verify reasoning evidence.")
    if "_decision_result" not in st.session_state:
        st.info("Select a case and generate recommendations. Optional assumptions may remain blank.")
        return
    a,result=st.session_state["_decision_result"]
    f=result["facts"]
    sid=signature(result)[:16]+"_"+str(st.session_state.get("_review_generation",0))
    st.subheader("Submitted scenario")
    st.caption(f"{provider} · {target} · {experiment} · {d.MODE_LABELS[mode]} · {a.selected_level:.0%} nominal interval")
    if result["status"]=="blocked":
        st.error("Evidence blocked: forecast-dependent advice withheld.")
    else:
        cols=st.columns(3)
        cols[0].metric("Predicted attendance",d.safe_number(f["prediction"]))
        cols[1].metric("Lower bound",d.safe_number(f["lower"]))
        cols[2].metric("Upper bound",d.safe_number(f["upper"]))
        st.caption(f'Origin: {f["origin_period"]} · Decision: {f["decision_date"]}')
        if result["status"]=="review_incomplete":
            st.warning("Review incomplete: some required or requested facts are unavailable.")
    for issue in result["unresolved_inputs"]:
        st.write("**"+issue["context"].title()+"**: "+issue["reason"])
    arithmetic=result["scenario_arithmetic"]
    if "capacity" in arithmetic:
        cap=arithmetic["capacity"]
        st.subheader("Capacity comparison")
        x,y,z=st.columns(3)
        x.metric("Assumed capacity",d.safe_number(cap["assumed_capacity"],2))
        y.metric("Forecast minus assumption",d.safe_number(cap["forecast_minus_assumption"],2))
        z.metric("Upper bound minus assumption",d.safe_number(cap["upper_minus_assumption"],2))
        scenario_plot(f)
        st.caption(cap["interpretation"])
    if "demand" in arithmetic:
        st.metric("Predicted change vs reference",d.safe_number(arithmetic["demand"]["point_change_pct"],2)+"%")
    if "width" in arithmetic:
        st.metric("Relative interval width",d.safe_number(arithmetic["width"]["relative_width_pct"],2)+"%")
    st.subheader("Ranked recommendations")
    if not result["recommendations"]:
        st.info("No recommendation available for the known facts. Review unresolved information; this is not a clearance.")
    reviews={}
    for rec in result["recommendations"]:
        with st.container(border=True):
            st.caption(rec["priority"]+" · "+PRIORITY[rec["priority"]]+" · "+", ".join(rec["rule_ids"]))
            st.markdown("**"+rec["title"]+"**")
            for trigger in rec["triggers"]:
                st.write(trigger["rule_id"]+": "+trigger["rationale"])
            with st.expander("Evidence and limitations"):
                for ev in rec["evidence"]:
                    st.write(ev["id"]+": "+ev["title"])
                    st.caption(ev["contribution"])
                    if ev.get("url"):
                        st.markdown("[Source]("+ev["url"]+")")
                for item in rec["limitations"]:
                    st.write("• "+item)
            aid=rec["action_id"]
            disposition=st.selectbox("Human review disposition",REVIEW_STATES,key="review_"+sid+"_"+aid)
            notes=st.text_area("Review notes / proposed modification (optional, no personal data)",key="notes_"+sid+"_"+aid)
            reviews[aid]={"disposition":disposition,"notes":notes}
    st.caption("Review choices do not execute actions or change model results. Notes remain session-local unless downloaded.")
    try:
        payload=review_export(result,a,reviews)
        st.download_button("Download decision review (JSON)",json.dumps(payload,indent=2,allow_nan=False),
            file_name=f"decision_review_{provider}_{target}_{experiment}.json",mime="application/json",key="decision_export")
    except ValueError as exc:
        st.warning(str(exc))
    with st.expander("Complete inference trace (all 15 rules)"):
        views.table(pd.DataFrame([{"Rule":t["rule_id"],"Priority":t["priority"],"Status":t["status"],
             "Blocked by":", ".join(t["blocked_by"]),"Action":t["action_id"]} for t in result["inference_trace"]]))
        selected=st.selectbox("Inspect rule condition",[t["rule_id"] for t in result["inference_trace"]],key="trace_"+sid)
        trace=next(t for t in result["inference_trace"] if t["rule_id"]==selected)
        views.table(pd.DataFrame(leaves(trace["condition_trace"])))
        st.write(trace["rationale"])
        st.json(trace["condition_trace"])
    with st.expander("Working memory and provenance"):
        st.json(f)
        st.json(result.get("forecast_context",{}))
        st.json(result["knowledge_sha256"])
    if st.button("Compare all four forecasting configurations",key="decision_compare"):
        with st.spinner("Comparing selected configurations without reselection…"):
            st.session_state["_decision_comparison"]=st.session_state["_inference_engine"].compare_models(provider,target,experiment,mode,a)
    if "_decision_comparison" in st.session_state:
        comparison=st.session_state["_decision_comparison"]
        views.table(pd.DataFrame([{"Model":v["experiment"],"Forecast":v["prediction"],"Status":v["status"],
                 "Rules":", ".join(v["triggered_rule_ids"])} for v in comparison["comparisons"]]))
        st.caption("Selected configuration remains "+comparison["selected_experiment"]+". No automatic model reselection.")
    st.caption(result["limitation"])
