"""Restore only exact hash-matching V1.4 line-ending damage; dry run by default."""
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

def sha(b):return hashlib.sha256(b).hexdigest()

def plan(repo):
    root=Path(repo)/"results/v14"
    changes=[];errors=[]
    for stage in ("benchmarks","n24_reliability","n25_decision_population"):
        try:
            m=json.loads((root/stage/"metadata.json").read_text(encoding="utf-8"))
            hashes=m["sha256"]
            if not isinstance(hashes,dict) or not hashes:raise ValueError("No fingerprints")
            for name,digest in hashes.items():
                if Path(name).name!=name or "/" in name or "\\" in name or not name.endswith(".csv"):raise ValueError("Invalid evidence path")
                p=root/stage/name
                data=p.read_bytes()
                if sha(data)==digest:continue
                repaired=data.replace(b"\r\n",b"\n")
                if sha(repaired)!=digest:
                    errors.append(f"{stage}/{name}: not an exact line-ending match")
                else:changes.append((p,data,repaired,digest))
        except (OSError,ValueError,KeyError,TypeError) as exc:errors.append(f"{stage}: {exc}")
    return changes,errors

def repair(repo,apply=False):
    repo=Path(repo).resolve()
    changes,errors=plan(repo)
    for p,_,_,_ in changes:print("Exact repair available:",p.relative_to(repo))
    for e in errors:print("BLOCKED:",e)
    if errors:raise ValueError("Unresolved evidence mismatch; no files changed")
    if not changes:print("All registered V1.4 CSV fingerprints match.");return
    if not apply:print("Dry run only. Use --apply to repair exact matches, preserving originals.");return
    backup=repo/".work"/("v14_evidence_backup_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid4().hex[:8])
    for p,old,_,_ in changes:
        if p.read_bytes()!=old:raise ValueError("Evidence changed during repair")
        q=backup/p.relative_to(repo);q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(old)
    for p,old,new,digest in changes:
        if p.read_bytes()!=old:raise ValueError("Evidence changed during repair")
        p.write_bytes(new)
        if sha(p.read_bytes())!=digest:raise ValueError("Repair verification failed")
    print("Exact SHA-256 matches restored. Original bytes preserved in",backup)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--apply",action="store_true")
    args=parser.parse_args()
    repair(args.repo,args.apply)
