"""N30: explicit two-action expected utility, with exploratory empirical scenarios."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
import json
import math
import numpy as np
import pandas as pd
from app import neural_evidence as ev

ACTIONS=("routine_planning","contingency_review")
STATES=("within_threshold","above_threshold")
CAL_END=pd.Timestamp("2025-11-01")

@dataclass(frozen=True)
class Utilities:
    # Dimensionless hypothetical preferences, not measured costs or effects.
    routine_within: float
    routine_above: float
    review_within: float
    review_above: float

    def matrix(self):
        m=np.asarray([[self.routine_within,self.routine_above],
                      [self.review_within,self.review_above]],dtype=float)
        if not np.isfinite(m).all() or (np.abs(m)>1e9).any():
            raise ValueError("Utilities must be finite, bounded values on a common scale")
        return m

def evaluate(p: float, u: Utilities):
    p=float(p)
    if not math.isfinite(p) or not 0<=p<=1:
        raise ValueError("Probability must lie in [0, 1]")
    scores=u.matrix()@np.array([1-p,p])
    delta=float(scores[1]-scores[0])
    tie=math.isclose(float(scores[0]),float(scores[1]),rel_tol=1e-12,abs_tol=1e-9)
    return {"p_above":p,"eu_routine":float(scores[0]),"eu_review":float(scores[1]),
            "review_minus_routine":delta,"preferred_action":"tie" if tie else ACTIONS[int(np.argmax(scores))]}

def decision_threshold(u: Utilities):
    m=u.matrix()
    d0=float(m[1,0]-m[0,0]); d1=float(m[1,1]-m[0,1])
    if math.isclose(d0,d1,rel_tol=1e-12,abs_tol=1e-9):
        return {"status":"all_tie" if abs(d0)<=1e-9 else "no_crossover","p_equal":None}
    root=-d0/(d1-d0)
    return {"status":"crossover" if 0<=root<=1 else "no_crossover","p_equal":float(root) if 0<=root<=1 else None}

def sensitivity(u: Utilities):
    threshold=decision_threshold(u)
    grid=set(np.linspace(0,1,101).tolist())
    if threshold["p_equal"] is not None:grid.add(threshold["p_equal"])
    return pd.DataFrame([evaluate(p,u) for p in sorted(grid)])

def residual_pool(predictions,model):
    if model not in ("E01c","residual_lstm","residual_mlp"):
        raise ValueError("Model outside declared decision candidates")
    p=predictions.loc[predictions.model.eq(model)&predictions.seed.eq(-1 if model=="E01c" else 42)].copy()
    months=pd.to_datetime(p.target_period)
    p=p.loc[months.between("2025-01-01",CAL_END)].copy()
    if len(p)!=1331 or p.duplicated(["org_code","target_period"]).any():
        raise ValueError("Incomplete Jan-Nov calibration cohort")
    if not np.isfinite(p[["actual","prediction","baseline"]].to_numpy()).all() or (p[["actual","prediction","baseline"]]<0).any().any():
        raise ValueError("Invalid calibration records")
    return ((p.actual-p.prediction)/np.maximum(p.baseline,1)).to_numpy()

def empirical_probability(prediction, baseline, threshold, residuals):
    """Empirical fraction of scaled residual scenarios strictly exceeding threshold."""
    x=np.asarray([prediction,baseline,threshold],float)
    r=np.asarray(residuals,float)
    if not np.isfinite(x).all() or (x<0).any() or x[2]<=0 or r.ndim!=1 or len(r)==0 or not np.isfinite(r).all():
        raise ValueError("Invalid scenario inputs")
    scenarios=np.maximum(x[0]+max(x[1],1)*r,0)
    return float(np.mean(scenarios>x[2]))

def run(repo, *, reliability_run, provider, target, model, threshold, utilities):
    repo=Path(repo).resolve()
    # N29 links the accepted three-seed validation and retrospective runs.
    b=ev.load_reliability(repo,reliability_run)
    m=b["metadata"]
    v=ev.load_forecasts(repo,"N27",m["validation_run"],"validation")
    t=ev.load_forecasts(repo,"N27",m["test_run"],"test")
    r=residual_pool(v["tables"]["predictions"],model)
    p=t["tables"]["predictions"]
    target=pd.Timestamp(target)
    case=p.loc[p.model.eq(model)&p.seed.eq(-1 if model=="E01c" else 42)&p.org_code.eq(provider)&pd.to_datetime(p.target_period).eq(target)]
    if len(case)!=1: raise ValueError("Provider/target/model case unavailable")
    # Deliberately do not use actual target outcome in decision arithmetic.
    row=case.iloc[0]
    if pd.Timestamp(row.origin_period)<CAL_END: raise ValueError("Calibration unavailable at origin")
    prob=empirical_probability(row.prediction,row.baseline,threshold,r)
    result=evaluate(prob,utilities)
    result.update({"provider":provider,"target":str(target.date()),"origin":str(row.origin_period),
                   "decision_date":str(row.decision_date),"model":model,"prediction":float(row.prediction),
                   "baseline":float(row.baseline),"hypothetical_threshold":float(threshold),
                   "probability_source":"Jan-Nov 2025 pooled signed baseline-scaled residuals; exploratory",
                   "calibration_rows":len(r),"utilities":asdict(utilities),"decision_threshold":decision_threshold(utilities),
                   "status":"hypothetical advisory comparison; human review required"})
    dest=repo/"outputs/models/expected_utility"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid4().hex[:8])
    dest.mkdir(parents=True,exist_ok=False)
    (dest/"scenario.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    sensitivity(utilities).to_csv(dest/"sensitivity.csv",index=False)
    pd.DataFrame(utilities.matrix(),index=ACTIONS,columns=STATES).rename_axis("action").to_csv(dest/"utility_matrix.csv")
    meta={"stage":"N30","scope":"exploratory retrospective scenario, not evaluated decision policy",
          "reliability_run":reliability_run,"reliability_metadata_sha256":b["metadata_sha256"],
          "validation_run":v["run"],"validation_metadata_sha256":v["metadata_sha256"],
          "test_run":t["run"],"test_metadata_sha256":t["metadata_sha256"],"calibration_end":str(CAL_END.date()),
          "limitations":"No real capacity, costs, intervention effects or validated conditional probabilities. Residual exchangeability and transport across providers/months are assumptions. Utilities are elicited or illustrative. No automatic action.",
          "sha256":{f.name:ev.sha(f) for f in sorted(dest.iterdir())}}
    (dest/"metadata.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return dest,result
