"""N23: independent scenario-oracle evaluation of the unchanged N22 engine."""
from __future__ import annotations
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4
import math

from src.models import inference_engine as ie
from src.models import knowledge_base as kb
from src.models.scenario_engine import PlanningAssumptions as A

SPEC="evaluation/n23_scenarios.json"
EXPECTED_IDS=[f"SC{i:02d}" for i in range(1,48)]
CONFLICT_IDS=[f"CF{i:02d}" for i in range(1,11)]
RULE_IDS=list(kb.RULE_IDS)
ACTION_KEYS=("action_id","priority","rule_ids")


def merge(base,patch):
    out=copy.deepcopy(base)
    for key,value in patch.items():
        out[key]=merge(out[key],value) if isinstance(value,dict) and isinstance(out.get(key),dict) else copy.deepcopy(value)
    return out


def load_spec(repo):
    raw=(Path(repo)/SPEC).read_bytes()
    spec=json.loads(raw)
    ids=[c["id"] for c in spec["scenarios"]]+[spec["comparison"]["id"]]
    if ids!=EXPECTED_IDS or spec["version"]!="1.0.0" or spec["status"]!="research_prototype":
        raise ValueError("Unexpected N23 oracle inventory")
    if set(spec["acceptance"].values())!={1}:
        raise ValueError("Acceptance thresholds must be exact")
    return spec,hashlib.sha256(raw).hexdigest()


def invoke(knowledge,record,assumptions=None,adapter=None):
    flags={"verified":True}
    flags.update(adapter or {})
    facts,issues,arithmetic=ie._build_facts(record,A(**(assumptions or {})),**flags)
    return ie._infer(knowledge,facts,issues,arithmetic)


def action_signature(result):
    return [{k:r[k] for k in ACTION_KEYS} for r in result["recommendations"]]


def check_tree(node,tree,facts):
    """Recompute truth from trace operands without calling N22's interpreter."""
    if "all" in node or "any" in node:
        group="all" if "all" in node else "any"
        children=tree.get("children",[])
        if tree.get("operator")!=group or len(children)!=len(node[group]):
            return False,None
        checked=[check_tree(n,t,facts) for n,t in zip(node[group],children)]
        values=[v for _,v in checked]
        if group=="all":
            truth=False if any(v is False for v in values) else None if any(v is None for v in values) else True
        else:
            truth=True if any(v is True for v in values) else None if any(v is None for v in values) else False
        return all(ok for ok,_ in checked) and tree.get("truth") is truth,truth
    left=facts.get(node["fact"])
    right=facts.get(node["rhs_fact"]) if "rhs_fact" in node else node["value"]
    if left is None or right is None:
        truth=None
    else:
        op=node["operator"]
        if op=="eq": truth=left==right
        elif op=="gt": truth=left>right
        elif op=="gte": truth=left>=right
        elif op=="lt": truth=left<right
        elif op=="lte": truth=left<=right
        else: return False,None
    ok=(tree.get("fact")==node["fact"] and tree.get("operator")==node["operator"] and
        tree.get("left_value")==left and tree.get("right_value")==right and
        tree.get("rhs_fact")==node.get("rhs_fact") and tree.get("truth") is truth)
    return ok,truth


def trace_assessment(result,knowledge):
    traces=result["inference_trace"]
    rules={r["rule_id"]:r for r in knowledge["rules"]}
    active=result["triggered_rule_ids"]
    refs={e["id"]:e for e in knowledge["evidence"]}
    if [t["rule_id"] for t in traces]!=RULE_IDS:
        return False
    if result.get("human_review_required") is not True or len(active)!=len(set(active)):
        return False
    for t in traces:
        rid=t["rule_id"]; r=rules[rid]
        ok,truth=check_tree(r["conditions"],t["condition_trace"],result["facts"])
        if not ok or t["truth"] is not truth or t["priority"]!=r["priority"] or t["scope"]!=r["scope"]:
            return False
        if t["evidence_refs"]!=r["evidence_refs"] or t["limitations"]!=r["limitations"] or t["rationale"]!=r["rationale"]:
            return False
        blockers=t["blocked_by"]
        if blockers:
            if t["status"]!="suppressed" or rid in active:
                return False
            for b in blockers:
                if b=="incomplete_review_facts":
                    if rid!="R15" or result["facts"]["review_facts_complete"]:
                        return False
                elif b not in active:
                    return False
                elif b not in ("R01","R02") and rid!="R15" and r["scope"] not in knowledge["policy"]["scoped_blocks"].get(b,[]):
                    return False
        else:
            if t["status"]!=("triggered" if truth is True else "unknown" if truth is None else "false"):
                return False
            if (rid in active)!=(truth is True):
                return False
    trace_by={t["rule_id"]:t for t in traces}
    grouped=[]
    seen=[]
    for rec in result["recommendations"]:
        ids=rec["rule_ids"]
        if not ids or rec["action_id"] in seen or rec["human_review_required"] is not True:
            return False
        seen.append(rec["action_id"])
        if [v["rule_id"] for v in rec["triggers"]]!=ids:
            return False
        if any(rules[rid]["action"]["id"]!=rec["action_id"] for rid in ids):
            return False
        if rec["priority"]!=min(rules[rid]["priority"] for rid in ids):
            return False
        expected_refs=list(dict.fromkeys(v for rid in ids for v in rules[rid]["evidence_refs"]))
        expected_limits=list(dict.fromkeys(v for rid in ids for v in rules[rid]["limitations"]))
        if rec["evidence_refs"]!=expected_refs or rec["evidence"]!=[refs[v] for v in expected_refs] or rec["limitations"]!=expected_limits:
            return False
        for trigger in rec["triggers"]:
            rid=trigger["rule_id"]
            if (trigger["condition_trace"]!=trace_by[rid]["condition_trace"] or trigger["rationale"]!=rules[rid]["rationale"]
                    or trigger["evidence_refs"]!=rules[rid]["evidence_refs"] or trigger["limitations"]!=rules[rid]["limitations"]):
                return False
        grouped.extend(ids)
    if len(grouped)!=len(active) or set(grouped)!=set(active):
        return False
    if active!=sorted(active,key=lambda rid:(rules[rid]["priority"],rid)):
        return False
    if [rec["rule_ids"][0] for rec in result["recommendations"]]!=list(dict.fromkeys(next(ids[0] for ids in [r["rule_ids"] for r in result["recommendations"]] if rid in ids) for rid in active)):
        return False
    try:
        json.dumps(result,allow_nan=False)
    except (ValueError,TypeError):
        return False
    return True


def compare_expected(result,expected):
    checks={
      "status":result["status"]==expected["status"],
      "rules":result["triggered_rule_ids"]==expected["rule_ids"],
      "actions":action_signature(result)==expected["actions"],
      "unresolved":sorted(x["context"] for x in result["unresolved_inputs"])==sorted(expected["unresolved_contexts"]),
      "specified_trace":all(next(t["status"] for t in result["inference_trace"] if t["rule_id"]==rid)==status for rid,status in expected["trace"].items()),
      "arithmetic":all(group in result["scenario_arithmetic"] and
          all(math.isclose(result["scenario_arithmetic"][group][name],value,rel_tol=1e-10,abs_tol=1e-10)
              for name,value in fields.items()) for group,fields in expected["arithmetic"].items())
    }
    return checks


def run_scenarios(repo):
    spec,digest=load_spec(repo)
    knowledge=kb.load_knowledge_base(repo)
    rows=[]; traces=[]
    for c in spec["scenarios"]:
        record=merge(spec["base_record"],c["record_patch"])
        result=invoke(knowledge,record,c["assumptions"],c["adapter"])
        checks=compare_expected(result,c["expected"])
        trace_ok=trace_assessment(result,knowledge)
        deterministic=result==invoke(knowledge,record,c["assumptions"],c["adapter"])
        rows.append({"scenario_id":c["id"],"group":c["group"],"description":c["description"],
          "expected_rules":"|".join(c["expected"]["rule_ids"]),"actual_rules":"|".join(result["triggered_rule_ids"]),
          "expected_actions":"|".join(a["action_id"] for a in c["expected"]["actions"]),
          "actual_actions":"|".join(a["action_id"] for a in result["recommendations"]),
          "expected_status":c["expected"]["status"],"actual_status":result["status"],
          "conflict_ids":"|".join(c["conflict_ids"]),"agreement":all(checks.values()),
          "trace_complete":trace_ok,"deterministic":deterministic,"passed":all(checks.values()) and trace_ok and deterministic,
          "failed_checks":"|".join(k for k,v in checks.items() if not v)})
        traces.append({"scenario_id":c["id"],"source":"synthetic","expected":c["expected"],"checks":checks,"result":result})
    row,detail=run_comparison(repo,spec,knowledge)
    rows.append(row); traces.append(detail)
    return rows,traces,knowledge,digest


def run_comparison(repo,spec,knowledge):
    """Exercise N22 public compare_models with an explicitly synthetic provider."""
    c=spec["comparison"]
    class SyntheticForecasts:
        def get_snapshot_forecast(self,provider,target,experiment):
            return merge(spec["base_record"],{"org_code":provider,"prediction":c["predictions"][experiment],"experiment":experiment})
    class SyntheticAdapter(ie.InferenceEngine):
        def _get_engine(self):
            return SyntheticForecasts()
    engine=SyntheticAdapter(repo)
    def once():
        return engine.compare_models("SYNTHETIC","2026-10-01",selected=c["selected"],mode="snapshot",assumptions=A(**c["assumptions"]))
    result=once()
    comparison={r["experiment"]:r["triggered_rule_ids"] for r in result["comparisons"]}
    selected=result["selected_recommendations"]
    checks={"all_model_rules":comparison==c["expected_rules"],
            "model_order":[r["experiment"] for r in result["comparisons"]]==["E01","E02","E03","E05"],
            "selected":result["selected_experiment"]==c["expected_selected"] and selected["experiment"]==c["expected_selected"],
            "no_reselection":result["automatic_reselection"] is False,
            "selected_rules":selected["triggered_rule_ids"]==c["expected_rules"][c["selected"]],
            "predictions":{r["experiment"]:r["prediction"] for r in result["comparisons"]}==c["predictions"],
            "selected_action":action_signature(selected)==[{"action_id":"REVIEW_CAPACITY_AND_CONTINGENCY","priority":"P2","rule_ids":["R12"]}]}
    trace_ok=trace_assessment(selected,knowledge)
    deterministic=once()==result
    row={"scenario_id":c["id"],"group":"conflict","description":"Different model forecasts; selected E05 retained",
         "expected_rules":"R12","actual_rules":"|".join(selected["triggered_rule_ids"]),
         "expected_actions":"REVIEW_CAPACITY_AND_CONTINGENCY","actual_actions":"|".join(a["action_id"] for a in selected["recommendations"]),
         "expected_status":"advisory","actual_status":selected["status"],"conflict_ids":"CF10",
         "agreement":all(checks.values()) and selected["status"]=="advisory",
         "trace_complete":trace_ok,"deterministic":deterministic,
         "passed":all(checks.values()) and selected["status"]=="advisory" and trace_ok and deterministic,
         "failed_checks":"|".join(k for k,v in checks.items() if not v)}
    return row,{"scenario_id":c["id"],"source":"synthetic comparison","expected":c,"checks":checks,"result":selected,"comparison":result}


def sensitivity(repo,knowledge):
    spec,_=load_spec(repo)
    s=spec["sensitivity"]; rows=[]
    def add(family,x,setting,expected,record,assumptions):
        r=invoke(knowledge,record,assumptions)
        actual="|".join(r["triggered_rule_ids"])
        rows.append({"family":family,"input":x,"setting":setting,"expected_rule":expected,"actual_rule":actual,
                     "passed":actual==expected and trace_assessment(r,knowledge)})
    for level in s["capacity"]["levels"]:
        for x,expected in zip(s["capacity"]["assumptions"],s["capacity"]["expected"][".8" if level==.8 else ".95"]):
            add("capacity",x,level,expected,spec["base_record"],{"capacity_review_requested":True,"assumed_capacity":x,"capacity_comparable":True,"selected_level":level})
    for tol,expected_row in zip(s["demand"]["tolerances"],s["demand"]["expected"]):
        for p,expected in zip(s["demand"]["predictions"],expected_row):
            add("demand",p,tol,expected,merge(spec["base_record"],{"prediction":p}),
                {"demand_review_requested":True,"historical_reference":100,"reference_comparable":True,"demand_tolerance_pct":tol})
    for level in (.8,.95):
        for tol,expected in zip(s["width"]["tolerances"],s["width"]["expected"][".8" if level==.8 else ".95"]):
            add("width",tol,level,expected,spec["base_record"],{"width_review_requested":True,"width_tolerance_pct":tol,"selected_level":level})
    return rows


def coverage(rows,traces):
    successful={r["scenario_id"] for r in rows if r["passed"]}
    rule_rows=[]
    for rid in RULE_IDS:
        statuses={k:0 for k in ("triggered","false","unknown","suppressed")}
        for t in traces:
            item=next(i for i in t["result"]["inference_trace"] if i["rule_id"]==rid)
            statuses[item["status"]]+=1
        expected=[r["scenario_id"] for r in rows if rid in r["expected_rules"].split("|")]
        rule_rows.append({"rule_id":rid,**statuses,"expected_trigger_cases":len(expected),
                          "covered":bool(set(expected)&successful)})
    conflicts=[{"conflict_id":cid,"scenarios":"|".join(r["scenario_id"] for r in rows if cid in r["conflict_ids"].split("|")),
                "covered":any(r["passed"] and cid in r["conflict_ids"].split("|") for r in rows)}
               for cid in CONFLICT_IDS]
    return rule_rows,conflicts


def real_demonstrations(repo):
    """Optional N20 public API integration, not independent rule effectiveness evidence."""
    if not (Path(repo)/"outputs/models/reliability/20261129T224835Z_d6e32cfb").exists():
        return [],"not_run_original_evidence_absent"
    engine=ie.InferenceEngine(repo)
    n20=engine._get_engine()
    data=n20.evidence["test"]
    subset=data.loc[data.experiment.eq("E02")].sort_values(["target_period","org_code"])
    # Fixed, non-error-based first case in each observed cluster/envelope stratum.
    selected=subset.groupby(["cluster_variable","cluster_outside_envelope"],sort=True).head(1)
    results=[]
    for row in selected.itertuples(index=False):
        provider=str(row.org_code); target=row.target_period.date().isoformat()
        record=n20.get_retrospective(provider,target,"E02",include_observed=False)
        p=record["prediction"]
        # Hypothetical assumption equals point forecast; never actual capacity.
        result=engine.recommend(provider,target,assumptions=A(capacity_review_requested=True,assumed_capacity=p,capacity_comparable=True))
        results.append(real_check(result,record,engine.knowledge,"retrospective_stratum"))
    for month in ("2026-10-01","2026-11-01"):
        cases=n20.available_cases("snapshot")
        choices=cases.loc[cases.common_complete & cases.target_period.eq(month)].sort_values("org_code")
        if choices.empty:
            raise ValueError("No complete snapshot case for "+month)
        provider=str(choices.iloc[0].org_code)
        record=n20.get_snapshot_forecast(provider,month,"E02")
        result=engine.recommend(provider,month,mode="snapshot",assumptions=A(capacity_review_requested=True,assumed_capacity=record["prediction"],capacity_comparable=True))
        results.append(real_check(result,record,engine.knowledge,"snapshot_first_complete"))
    return results,"passed" if results and all(r["passed"] for r in results) else "failed"


def real_check(result,record,knowledge,selection):
    # Independent checks of integration, not full scenario oracle or outcome validation.
    p=record["prediction"]
    i=next(x for x in record["prediction_intervals"] if x["nominal_level"]==.8)
    capacity_expected="R13" if p<i["upper"] else "R14"
    expected_outside=record["operational_profile"]["centroid_distance"]>record["operational_profile"]["development_distance_p95"]
    rules=result["triggered_rule_ids"]
    passed=(result["status"]!="blocked" and result["facts"]["prediction"]==p and
            set(rules)&{"R11","R12","R13","R14"}=={capacity_expected} and
            ("R04" in rules)==expected_outside and "R15" not in rules and trace_assessment(result,knowledge))
    return {"selection":selection,"provider":record["org_code"],"target":record["target_period"],"mode":record["mode"],
            "prediction":p,"assumed_capacity":p,"capacity_rule_expected":capacity_expected,
            "actual_rules":"|".join(rules),"outside_envelope":expected_outside,"passed":passed}


def evaluate(repo,include_real=False):
    rows,traces,knowledge,digest=run_scenarios(repo)
    sweeps=sensitivity(repo,knowledge)
    rule_rows,conflicts=coverage(rows,traces)
    rate=lambda records,key:sum(bool(r[key]) for r in records)/len(records)
    metrics={"scenario_exact_match":rate(rows,"agreement"),"rule_coverage":rate(rule_rows,"covered"),
             "conflict_coverage":rate(conflicts,"covered"),"sensitivity_agreement":rate(sweeps,"passed"),
             "trace_completeness":rate(rows,"trace_complete"),"determinism":rate(rows,"deterministic")}
    real,status=real_demonstrations(repo) if include_real else ([],"not_requested")
    return {"scenarios":rows,"traces":traces,"sensitivity":sweeps,"rule_coverage":rule_rows,"conflicts":conflicts,
            "real_demonstrations":real,"real_status":status,"metrics":metrics,
            "synthetic_passed":all(v==1 for v in metrics.values()) and all(r["passed"] for r in rows),
            "oracle_sha256":digest,"knowledge_sha256":knowledge["sha256"],
            "human_evaluation_status":"not_conducted"}


def _csv(path,rows):
    if not rows:
        raise ValueError("Empty evaluation table")
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_evaluation(result,root):
    import matplotlib.pyplot as plt
    root=Path(root)
    figs=[]
    fig,ax=plt.subplots(figsize=(10,4.5))
    labels=[r["rule_id"] for r in result["rule_coverage"]]
    ax.bar(labels,[r["triggered"] for r in result["rule_coverage"]])
    ax.set(title="Synthetic scenario rule activations",ylabel="Triggered cases",xlabel="Rule ID")
    ax.tick_params(axis="x",rotation=45)
    fig.tight_layout()
    figs.append(("rule_coverage.png",fig))
    fig,ax=plt.subplots(figsize=(8,4.5))
    for level in (.8,.95):
        rows=[r for r in result["sensitivity"] if r["family"]=="capacity" and r["setting"]==level]
        map_rule={"R11":0,"R12":1,"R13":2,"R14":3}
        ax.step([r["input"] for r in rows],[map_rule.get(r["actual_rule"],-1) for r in rows],where="post",marker="o",label=f"{level:.0%} nominal")
    ax.set(yticks=[0,1,2,3],yticklabels=["R11","R12","R13","R14"],xlabel="Hypothetical capacity (attendances)",ylabel="Capacity rule at sampled input",title="Capacity sensitivity — synthetic forecast = 100")
    ax.legend()
    fig.tight_layout()
    figs.append(("capacity_sensitivity.png",fig))
    fig,ax=plt.subplots(figsize=(8,4.5))
    for family in ("demand","width"):
        rows=[r for r in result["sensitivity"] if r["family"]==family]
        groups=sorted(set(r["setting"] for r in rows))
        rates=[sum(r["actual_rule"]!="R15" for r in rows if r["setting"]==g)/sum(r["setting"]==g for r in rows) for g in groups]
        # demand and width use different setting units; use separate figure below
        if family=="demand":
            ax.plot(groups,rates,marker="o")
    ax.set(xlabel="Demand-change tolerance (%)",ylabel="Share of synthetic cases activating direction rule",ylim=(0,1),title="Demand tolerance sensitivity")
    fig.tight_layout()
    figs.append(("demand_sensitivity.png",fig))
    fig,ax=plt.subplots(figsize=(8,4.5))
    for level in (.8,.95):
        rows=[r for r in result["sensitivity"] if r["family"]=="width" and r["setting"]==level]
        ax.step([r["input"] for r in rows],[int(r["actual_rule"]=="R05") for r in rows],where="post",marker="o",label=f"{level:.0%} nominal")
    ax.set(xlabel="Width tolerance (%)",ylabel="R05 activates",yticks=[0,1],title="Interval-width tolerance sensitivity")
    ax.legend()
    fig.tight_layout()
    figs.append(("width_sensitivity.png",fig))
    for filename,figure in figs:
        figure.savefig(root/filename,dpi=160,bbox_inches="tight")
        plt.close(figure)


def export(repo,result):
    run=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid4().hex[:8]
    root=Path(repo)/"outputs/models/decision_evaluation"/run
    root.mkdir(parents=True,exist_ok=False)
    for key in ("scenarios","sensitivity","rule_coverage","conflicts","real_demonstrations"):
        if result[key]:
            _csv(root/(key+".csv"),result[key])
    (root/"inference_traces.json").write_text(json.dumps(result["traces"],indent=2,allow_nan=False)+"\n",encoding="utf-8")
    plot_evaluation(result,root)
    metadata={k:result[k] for k in ("metrics","synthetic_passed","oracle_sha256","knowledge_sha256","real_status","human_evaluation_status")}
    metadata.update(run_id=run,scenario_count=len(result["scenarios"]),sensitivity_count=len(result["sensitivity"]),
                    real_count=len(result["real_demonstrations"]),scope="software_conformance_not_operational_effectiveness",
                    sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.iterdir())})
    (root/"evaluation_metadata.json").write_text(json.dumps(metadata,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return root
