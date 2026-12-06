"""Command-line adapter for the N20 research prototype."""
import argparse
import json
from pathlib import Path
from src.models.decision_support import DecisionSupportEngine, EXPERIMENTS, DEFAULT_EXPERIMENT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path.cwd())
    p.add_argument("--mode",choices=["retrospective","snapshot"],required=True)
    p.add_argument("--provider",required=True)
    p.add_argument("--target",required=True)
    p.add_argument("--experiment",choices=EXPERIMENTS,default=DEFAULT_EXPERIMENT)
    p.add_argument("--include-observed",action="store_true")
    a=p.parse_args()
    if a.mode=="snapshot" and a.include_observed:
        p.error("Observed outcomes are unavailable in snapshot mode")
    engine=DecisionSupportEngine(a.repo)
    if a.mode=="retrospective":
        record=engine.get_retrospective(a.provider,a.target,a.experiment,a.include_observed)
    else:
        record=engine.get_snapshot_forecast(a.provider,a.target,a.experiment)
    print(json.dumps(record,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
