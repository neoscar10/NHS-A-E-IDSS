"""N22: deterministic N21 forward-chaining advisory reasoning.

One primary pass, scoped suppression, then the derived fallback fact and R15.
Production entry point obtains verified records itself from N20.
"""
from __future__ import annotations
from datetime import date,timedelta
from pathlib import Path
import copy
import operator

from src.models import knowledge_base as kb
from src.models.scenario_engine import PlanningAssumptions, nonnegative, scenario_facts

OPS={"eq":operator.eq,"gt":operator.gt,"gte":operator.ge,"lt":operator.lt,"lte":operator.le}
EXPERIMENTS=("E01","E02","E03","E05")
MODES=("retrospective","snapshot")
LIMITATION=("Research prototype: proposed advisory actions require human judgement. "
            "No clinical escalation, staffing prescription, measured capacity assessment or automatic decision. "
            "Later retrospective evidence is explanatory context, not information available at the original decision date.")


def truth_all(values):
    values=tuple(values)
    return False if False in values else (None if None in values else True)


def truth_any(values):
    values=tuple(values)
    return True if True in values else (None if None in values else False)


def evaluate_condition(node,facts):
    """Return Strong Kleene truth and full tree trace, with no short-circuit loss."""
    for group in ("all","any"):
        if group in node:
            children=[evaluate_condition(c,facts) for c in node[group]]
            truth=(truth_all if group=="all" else truth_any)(v for v,_ in children)
            return truth,{"operator":group,"truth":truth,"children":[t for _,t in children]}
    left=facts.get(node["fact"])
    right=facts.get(node["rhs_fact"]) if "rhs_fact" in node else node["value"]
    truth=None if left is None or right is None else bool(OPS[node["operator"]](left,right))
    return truth,{"fact":node["fact"],"operator":node["operator"],"left_value":left,
                  "right_value":right,"rhs_fact":node.get("rhs_fact"),"truth":truth}


def _date(value):
    try:
        return date.fromisoformat(value) if type(value) is str and len(value)==10 else None
    except ValueError:
        return None


def _shift_month(value,months):
    index=value.year*12+value.month-1+months
    return date(index//12,index%12+1,1)


def _bool(value):
    return value if type(value) is bool else None


def _dict(value):
    return value if isinstance(value,dict) else {}


def _build_facts(record, assumptions, *, verified=False, archived_previous=None,
                 archived_cutoff_verified=False):
    """Internal adapter. Trust is supplied by the verified engine, not the user.

    archived_previous: prior adjacent scored origin cluster, or None.
    archived_cutoff_verified: N20 verifies N18 publication-aware fold evidence.
    """
    r=_dict(record)
    target,origin,decision=(_date(r.get(k)) for k in ("target_period","origin_period","decision_date"))
    p=nonnegative(r.get("prediction")) if r.get("status")=="available" else None
    timing=bool(target and origin and decision and target.day==1 and origin.day==1
                and origin==_shift_month(target,-2) and decision==target-timedelta(days=1))
    if r.get("mode")=="snapshot":
        training=_dict(r.get("training_context"))
        last=_date(training.get("training_max_target"))
        limit=_date(training.get("latest_permitted_label"))
        timing=bool(timing and last and limit==origin and last.day==1 and last<=origin
                    and training.get("target_observed_in_snapshot") is False)
    elif r.get("mode")=="retrospective":
        timing=bool(timing and archived_cutoff_verified is True)
    else:
        timing=False
    # A failed source never supplies planning facts.
    usable=verified is True and p is not None and timing
    intervals=r.get("prediction_intervals")
    intervals=intervals if isinstance(intervals,list) else []
    selected=[i for i in intervals if isinstance(i,dict) and type(i.get("nominal_level")) in (int,float)
              and i["nominal_level"]==assumptions.selected_level]
    i=selected[0] if len(selected)==1 else {}
    lower,upper=nonnegative(i.get("lower")),nonnegative(i.get("upper"))
    interval_valid=bool(usable and lower is not None and upper is not None and lower<=p<=upper)
    profile=_dict(r.get("operational_profile")) if usable else {}
    cluster=profile.get("cluster_id")
    cluster=cluster if type(cluster) is int and cluster in (0,1) else None
    distance,threshold=nonnegative(profile.get("centroid_distance")),nonnegative(profile.get("development_distance_p95"))
    outside=None
    if cluster is not None and distance is not None and threshold is not None:
        computed=distance>threshold
        if _bool(profile.get("outside_development_envelope")) is computed:
            outside=computed
    previous,changed,elapsed=None,None,None
    if cluster is not None and r.get("mode")=="snapshot":
        previous=_bool(profile.get("previous_state_known"))
        changed=_bool(profile.get("changed_from_previous")) if previous is True else None
        raw_elapsed=profile.get("elapsed_observed_state_months")
        elapsed=raw_elapsed if type(raw_elapsed) is int and raw_elapsed>=1 else None
    elif cluster is not None and r.get("mode")=="retrospective":
        previous=type(archived_previous) is int and archived_previous in (0,1)
        changed=cluster!=archived_previous if previous else None
    facts={"provider_code":r.get("org_code"),"target_period":target.isoformat() if target else None,
           "origin_period":origin.isoformat() if origin else None,"decision_date":decision.isoformat() if decision else None,
           "evidence_verified":verified is True,"forecast_available":p is not None,"temporal_valid":timing,
           "prediction":p if usable else None,"selected_level":assumptions.selected_level,
           "interval_valid":interval_valid,"lower":lower if interval_valid else None,
           "upper":upper if interval_valid else None,"cluster_id":cluster,
           "centroid_distance":distance,"development_distance_p95":threshold,"outside_development_envelope":outside,
           "previous_state_known":previous,"profile_changed":changed,"elapsed_observed_state_months":elapsed,
           "historical_reliability_context":None,"review_status":None}
    derived,issues,arithmetic=scenario_facts(facts["prediction"],facts["lower"],facts["upper"],interval_valid,assumptions)
    facts.update(derived)
    if usable:
        if not interval_valid:
            issues.append({"context":"interval","reason":"Selected prediction interval is missing or inconsistent."})
        if cluster is None or outside is None:
            issues.append({"context":"profile","reason":"Frozen profile or distance-envelope fact is unknown or inconsistent."})
        if previous is not True or changed is None:
            issues.append({"context":"transition","reason":"No confirmed adjacent assigned origin; do not infer persistence or transition."})
    facts["review_facts_complete"]=bool(usable and interval_valid and cluster is not None and outside is not None
                                        and previous is True and changed is not None and not issues)
    facts["no_other_recommendations"]=False
    # No arithmetic or post-evaluation context in a globally blocked result.
    if not usable:
        arithmetic={}
        issues=[{"context":"evidence","reason":"Available verified forecast with valid publication timing required."}]
    return facts,issues,arithmetic


def _validate_working_memory(facts,knowledge):
    # Unknown is permitted for unavailable source fields; fail-closed flags must be bool.
    if set(facts)!=set(knowledge["facts"]):
        raise ValueError("Working memory differs from N21 fact inventory")
    for key,value in facts.items():
        definition=knowledge["facts"][key]
        if value is None:
            if not definition["nullable"] and key not in {"provider_code","target_period","origin_period","decision_date"}:
                raise ValueError(f"Missing readiness fact: {key}")
            continue
        if definition["type"]=="object":
            if not isinstance(value,dict):
                raise ValueError(f"Invalid object fact: {key}")
        elif not kb._literal_valid(value,definition):
            raise ValueError(f"Invalid fact value: {key}")
        if definition["type"]=="date" and _date(value) is None:
            raise ValueError(f"Invalid date: {key}")


def _infer(knowledge,facts,issues,arithmetic):
    """Internal restricted interpreter, only invoked on adapter-built working memory."""
    facts=copy.deepcopy(facts)
    _validate_working_memory(facts,knowledge)
    rules=knowledge["rules"]
    by_id={r["rule_id"]:r for r in rules}
    policy=knowledge["policy"]
    traces={}
    active=[]
    def evaluate(rule,blocked_by=()):
        rid=rule["rule_id"]
        truth,tree=evaluate_condition(rule["conditions"],facts)
        status="suppressed" if blocked_by else ("triggered" if truth is True else ("unknown" if truth is None else "false"))
        traces[rid]={"rule_id":rid,"priority":rule["priority"],"scope":rule["scope"],"truth":truth,
                     "status":status,"blocked_by":list(blocked_by),"condition_trace":tree,
                     "action_id":rule["action"]["id"],"rationale":rule["rationale"],
                     "evidence_refs":list(rule["evidence_refs"]),"limitations":list(rule["limitations"])}
        if status=="triggered":
            active.append(rid)
    for rid in policy["global_guards"]:
        evaluate(by_id[rid])
    global_blockers=tuple(active)
    scoped=policy["scoped_blocks"]
    for rid in scoped:
        evaluate(by_id[rid],global_blockers)
    for r in rules:
        rid=r["rule_id"]
        if rid in traces or rid=="R15":
            continue
        blockers=global_blockers or tuple(b for b,scopes in scoped.items() if b in active and r["scope"] in scopes)
        evaluate(r,blockers)
    capacity=set(active)&set(policy["capacity_exclusive"])
    directions=set(active)&set(policy["direction_exclusive"])
    if not global_blockers:
        expected_capacity=1 if facts["capacity_context_valid"] and "R06" not in active else 0
        if len(capacity)!=expected_capacity or len(directions)>1:
            raise ValueError("Exclusive rule group contract violated")
    facts["no_other_recommendations"]=not active
    # Actual second forward-chaining phase uses derived result of first phase.
    evaluate(by_id["R15"],global_blockers or tuple(active) or (() if facts["review_facts_complete"] else ("incomplete_review_facts",)))
    ranked=sorted(active,key=lambda rid:(policy["priority_order"].index(by_id[rid]["priority"]),rid))
    grouped={}
    for rid in ranked:
        r=by_id[rid]
        action=r["action"]
        key=action["id"]
        if key not in grouped:
            grouped[key]={"action_id":key,"title":action["title"],"priority":r["priority"],
                          "priority_label":policy["priority_labels"][r["priority"]],
                          "suggested_owner":action["suggested_owner"],"human_review_required":True,
                          "rule_ids":[],"triggers":[],"evidence_refs":[],"limitations":[]}
        rec=grouped[key]
        rec["rule_ids"].append(rid)
        rec["triggers"].append({"rule_id":rid,"title":action["title"],"rationale":r["rationale"],
                                "condition_trace":traces[rid]["condition_trace"],"evidence_refs":r["evidence_refs"],
                                "limitations":r["limitations"]})
        for name in ("evidence_refs","limitations"):
            rec[name]=list(dict.fromkeys(rec[name]+r[name]))
    evidence={e["id"]:e for e in knowledge["evidence"]}
    for rec in grouped.values():
        rec["evidence"]=[copy.deepcopy(evidence[i]) for i in rec["evidence_refs"]]
    return {"status":"blocked" if global_blockers else ("review_incomplete" if issues else "advisory"),
            "knowledge_version":knowledge["version"],"knowledge_sha256":knowledge["sha256"],
            "facts":facts,"unresolved_inputs":issues,"scenario_arithmetic":arithmetic,
            "recommendations":list(grouped.values()),"inference_trace":[traces[r] for r in kb.RULE_IDS],
            "triggered_rule_ids":ranked,"human_review_required":True,"limitation":LIMITATION}


class InferenceEngine:
    """Production adapter: no public API accepts a claimed verified forecast."""
    def __init__(self,repo):
        self.repo=Path(repo).resolve()
        self.knowledge=kb.load_knowledge_base(self.repo)
        self._engine=None
        self._initialisation_error=None

    def _get_engine(self):
        if self._engine is None:
            from src.models.decision_support import DecisionSupportEngine
            self._engine=DecisionSupportEngine(self.repo)
        return self._engine

    def recommend(self,provider,target,experiment="E02",mode="retrospective",assumptions=None):
        a=assumptions if assumptions is not None else PlanningAssumptions()
        if not isinstance(a,PlanningAssumptions):
            raise TypeError("Use PlanningAssumptions")
        if not isinstance(provider,str) or not provider.strip() or experiment not in EXPERIMENTS or mode not in MODES:
            raise ValueError("Invalid provider, mode or configuration")
        t=_date(target)
        if t is None or t.day!=1:
            raise ValueError("Target must be an ISO month-start date")
        if (mode=="retrospective" and not date(2026,1,1)<=t<=date(2026,9,1)) or (mode=="snapshot" and t not in (date(2026,10,1),date(2026,11,1))):
            raise ValueError("Target outside supported evidence mode")
        verified=False
        previous=None
        archived_cutoff=False
        r={"org_code":provider,"target_period":target,"mode":mode,"status":"unavailable"}
        error=None
        try:
            engine=self._get_engine()
            candidate=(engine.get_retrospective(provider,target,experiment,include_observed=False)
                       if mode=="retrospective" else engine.get_snapshot_forecast(provider,target,experiment))
            if (candidate.get("org_code")!=provider or candidate.get("target_period")!=target
                    or candidate.get("experiment")!=experiment or candidate.get("mode")!=mode):
                raise ValueError("N20 returned an inconsistent forecast identity")
            r=candidate
            verified=True
            if mode=="retrospective" and r.get("status")=="available":
                # N20 verified the archived N18 fold cutoffs at construction.
                archived_cutoff=True
                previous_target=_shift_month(t,-1).isoformat()
                lookup=getattr(engine,"previous_assignment",None)
                if callable(lookup):
                    # V1.4: verified causal history, including the N17 December-2025 row for January 2026.
                    previous,_source=lookup(provider,target)
                elif t>date(2026,1,1):
                    prior=engine.get_retrospective(provider,previous_target,experiment,include_observed=False)
                    if prior.get("status")=="available" and prior.get("origin_period")==_shift_month(t,-3).isoformat():
                        previous=prior["operational_profile"]["cluster_id"]
        except (OSError,ValueError,AssertionError,KeyError,TypeError,ImportError,RuntimeError) as exc:
            verified=False
            error=type(exc).__name__  # no local paths or secrets
        facts,issues,arithmetic=_build_facts(r,a,verified=verified,archived_previous=previous,
                                           archived_cutoff_verified=archived_cutoff)
        if error:
            issues.append({"context":"source","reason":"N20 verification or forecast retrieval failed: "+error})
        result=_infer(self.knowledge,facts,issues,arithmetic)
        result.update(provider_code=provider,target_period=target,experiment=experiment,mode=mode)
        if result["status"]!="blocked":
            result["forecast_context"]={"provenance":copy.deepcopy(r.get("provenance",{})),
                "reliability_context":copy.deepcopy(r.get("reliability_context",{})),
                "context_timing":"Post-evaluation retrospective research context; not original-date evidence."}
        return result

    def compare_models(self,provider,target,selected="E02",mode="retrospective",assumptions=None):
        if selected not in EXPERIMENTS:
            raise ValueError("Invalid selected configuration")
        results=[self.recommend(provider,target,e,mode,assumptions) for e in EXPERIMENTS]
        return {"selected_experiment":selected,"automatic_reselection":False,
                "comparisons":[{"experiment":r["experiment"],"status":r["status"],
                                "prediction":r["facts"]["prediction"],"triggered_rule_ids":r["triggered_rule_ids"]}
                               for r in results],
                "selected_recommendations":next(r for r in results if r["experiment"]==selected),
                "limitation":"Comparisons do not automatically replace the selected model."}
