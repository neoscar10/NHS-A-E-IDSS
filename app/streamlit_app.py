"""Streamlit entry point for the independent A&E research prototype."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

import streamlit as st
from app import ui_data, views, decision_workspace, v14_panel, neural_panel, decision_panel, integrated_research

st.set_page_config(page_title="A&E Demand Intelligence",page_icon="📊",layout="wide",initial_sidebar_state="expanded")
st.markdown("""
<style>
.block-container {max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] {border-right: 1px solid #D8E3EC;}
[data-testid="stMetric"] {border: 1px solid #D8E3EC; border-radius: 8px; padding: 1rem; min-height: 100px;}
[data-testid="stMetricValue"] {font-size: clamp(1.15rem,2vw,1.85rem);}
h1, h2, h3 {letter-spacing: -0.02em;}
.idss-masthead {background:#003087;color:white;padding:.9rem 1.1rem;border-radius:8px;font-weight:700;letter-spacing:.06em;display:flex;flex-wrap:wrap;gap:.5rem;justify-content:space-between;align-items:center;font-size:.95rem;}
.idss-masthead span {font-size:.72rem;font-weight:500;letter-spacing:.03em;color:#dceafa;}
[data-testid="stMetric"] {background:#F7FAFC;border-top:3px solid #005EB8;}
[data-testid="stMetricLabel"] {white-space:normal;}
[data-testid="stSidebar"] [role="radiogroup"] {gap:.35rem;}
@media print {.idss-masthead {background:#fff;color:#003087;border:1px solid #003087;} .idss-masthead span {color:#003087;} [data-testid="stSidebar"],[data-testid="stHeader"] {display:none!important;} .block-container {padding:0;max-width:100%;}}
@media print { [data-testid="stDownloadButton"], [data-testid="stButton"], .vg-tooltip, #vg-tooltip-element, [role="tooltip"] {display:none!important;} [data-testid="stMetric"] {break-inside:avoid; page-break-inside:avoid;} [data-testid="stVegaLiteChart"] {break-inside:auto; page-break-inside:auto;} [data-testid="stTable"] {overflow:visible!important;} [data-testid="stTable"] table {width:100%!important; table-layout:fixed; font-size:9pt;} [data-testid="stTable"] th, [data-testid="stTable"] td {white-space:normal!important; overflow-wrap:anywhere;} h2,h3 {break-after:avoid; page-break-after:avoid;} [data-testid="stVerticalBlock"] {gap:.4rem!important;} .block-container {padding:.3rem!important;} }
</style>
""",unsafe_allow_html=True)

PAGES={
    "01 · Executive overview":integrated_research.overview,
    "02 · Demand forecasting":views.forecasting,
    "03 · Operational intelligence":views.operational,
    "04 · Explainable AI":views.explainability,
    "05 · Reliability and evaluation":views.evaluation,
    "06 · Methodology and governance":views.governance,
    "07 · Decision recommendations":decision_workspace.render,
    "08 · V1.4 corrective evidence":v14_panel.render,
    "09 · Neural forecasting laboratory":neural_panel.forecasting,
    "10 · Neural explainability":neural_panel.explainability,
    "11 · Neural uncertainty and reliability":neural_panel.reliability,
    "12 · Decision network and expected utility":decision_panel.utility,
    "13 · Probability and decision evaluation":decision_panel.probability,
}
# Pages that do not need the decision-support engine. Page 08 reads committed results only; pages 09 to 13
# read archived neural and probability outputs and show an unavailable notice when those are absent.
ENGINE_FREE={"01 · Executive overview","08 · V1.4 corrective evidence","09 · Neural forecasting laboratory",
             "10 · Neural explainability","11 · Neural uncertainty and reliability",
             "12 · Decision network and expected utility","13 · Probability and decision evaluation"}

with st.sidebar:
    st.title("A&E Intelligence")
    st.caption("Provider-level demand · Research prototype")
    page=st.radio("Navigation",list(PAGES),key="page")
    st.divider()
    st.caption("Frozen data through September 2026")
    st.caption("Independent academic prototype · not an official NHS product")
    if st.button("Reload verified evidence",key="reload"):
        for key in ("_idss_engine","_inference_engine","_n23_evaluation","_decision_result","_decision_comparison"):
            st.session_state.pop(key,None)
        st.rerun()

st.markdown('<div class="idss-masthead">A&amp;E DEMAND INTELLIGENCE <span>RESEARCH PROTOTYPE · V1.7 development</span></div>',unsafe_allow_html=True)
st.caption("England · Type 1 A&E · Historical research evidence · Human judgement required")
# The main forecasting and planning pages support both research routes.
# Neither route declares a final winner; the neural route uses verified
# historical evidence and cannot manufacture an unlabelled snapshot.
if page in ("02 · Demand forecasting","07 · Decision recommendations"):
    decision = page.startswith("07")
    prefix = "v17_decision" if decision else "v17_forecast"
    has_neural = bool(integrated_research.ne.candidates(ROOT,"N29"))
    route = st.radio("Forecasting approach",["Neural / calendar research","Classical forecasting and rules"],
                     index=0 if has_neural else 1,horizontal=True,key=prefix+"_route")
    if route == "Neural / calendar research":
        integrated_research.neural_case(prefix,decision=decision)
        st.stop()
    st.caption("Classical route: monthly forecasts from the statistical baseline or Gradient Boosting. "
               "The existing rule engine is retained; use the neural route for model-specific residual probabilities and expected utility.")
if page in ENGINE_FREE:
    PAGES[page]()
    st.stop()
try:
    # Session-local cache: N20 contains mutable snapshot inference caches.
    if "_idss_engine" not in st.session_state:
        with st.spinner("Verifying local evidence…"):
            st.session_state["_idss_engine"]=ui_data.load_engine(ROOT)
    engine=st.session_state["_idss_engine"]
    PAGES[page](engine)
except (FileNotFoundError,ValueError,AssertionError,ImportError,KeyError,OSError) as exc:
    st.error("Verified data or model evidence is unavailable. No forecast can be displayed for this request.")
    st.caption("Restore the original local evidence and environment; do not bypass the fingerprint checks.")
    st.info("Page 08 works without archived outputs. Pages 09–13 load research evidence independently.")
    with st.expander("Technical details"):
        st.code(f"{type(exc).__name__}: {exc}")
    st.stop()
