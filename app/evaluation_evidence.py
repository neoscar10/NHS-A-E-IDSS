"""Read-only access to the exact accepted N23 evidence."""
from pathlib import Path
import hashlib
import json
import io
import pandas as pd
from src.models.knowledge_base import load_knowledge_base

RUN="20261130T001935Z_c211d967"
METADATA_SHA256="b7e190c1e42ffe478eeebfb2b7d6f382cd26d9c59faca182d98a6bb75af06293"
FILES={"capacity_sensitivity.png","conflicts.csv","demand_sensitivity.png",
       "inference_traces.json","real_demonstrations.csv","rule_coverage.csv",
       "rule_coverage.png","scenarios.csv","sensitivity.csv","width_sensitivity.png"}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def load_evaluation(repo):
    repo=Path(repo)
    root=repo/"outputs/models/decision_evaluation"/RUN
    raw=(root/"evaluation_metadata.json").read_bytes()
    if sha(raw)!=METADATA_SHA256:
        raise ValueError("N23 accepted metadata fingerprint mismatch")
    m=json.loads(raw)
    if m["run_id"]!=RUN or set(m["sha256"])!=FILES:
        raise ValueError("N23 inventory mismatch")
    if m["knowledge_sha256"]!=load_knowledge_base(repo)["sha256"]:
        raise ValueError("N23 knowledge base differs from evaluated version")
    if m["oracle_sha256"]!=sha((repo/"evaluation/n23_scenarios.json").read_bytes()):
        raise ValueError("N23 scenario oracle differs from evaluated version")
    verified={}
    for name,digest in m["sha256"].items():
        blob=(root/name).read_bytes()
        if sha(blob)!=digest:
            raise ValueError("N23 evidence fingerprint mismatch: "+name)
        verified[name]=blob
    tables={name[:-4]:pd.read_csv(io.BytesIO(blob),keep_default_na=False)
            for name,blob in verified.items() if name.endswith(".csv")}
    s,t,r,c,real=(tables[k] for k in ("scenarios","sensitivity","rule_coverage","conflicts","real_demonstrations"))
    if (len(s),len(t),len(r),len(c),len(real))!=(47,58,15,10,5):
        raise ValueError("N23 population mismatch")
    if s.scenario_id.nunique()!=47 or r.rule_id.nunique()!=15 or c.conflict_id.nunique()!=10:
        raise ValueError("N23 duplicate keys")
    computed={"scenario_exact_match":float(s.agreement.mean()),"rule_coverage":float(r.covered.mean()),
              "conflict_coverage":float(c.covered.mean()),"sensitivity_agreement":float(t.passed.mean()),
              "trace_completeness":float(s.trace_complete.mean()),"determinism":float(s.deterministic.mean())}
    if computed!=m["metrics"] or not s.passed.all() or not real.passed.all() or m["real_status"]!="passed":
        raise ValueError("N23 reported results differ from evidence")
    return {"metadata":m,"tables":tables,"verified_files":len(verified),"metadata_sha256":sha(raw)}
