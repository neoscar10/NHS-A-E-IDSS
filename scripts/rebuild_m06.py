"""V1.4: rebuild M01-M06 from the committed raw CSVs in an isolated, Git-ignored workspace.

The repository is copied (tracked sources only: no .git, outputs, data/processed or .work)
into ``.work/v14_rebuild/`` and the unchanged M01-M06 runners are executed there with
their tests enabled. Nothing under the tracked ``docs/evidence`` tree is modified.

Usage:  python scripts/rebuild_m06.py [--workspace .work/v14_rebuild] [--keep]
Prints the path of the rebuilt ``ae_provider_calendar_final.csv``.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IGNORE = shutil.ignore_patterns(".git", ".work", "outputs", "__pycache__", ".pytest_cache",
                                "staging", "quality", "m04", "m05", "m06", "results", ".venv")

STAGE_CODE = r"""
import sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from src.data import data_preprocessing as p, longitudinal_preparation as l, dataset_finalisation as f
root = Path('.')
a = p.run_preprocessing(root)['summary']
b = l.run_longitudinal(root, m04_run_id=a['run_id']); b = b.get('summary', b)
c = f.run_finalise(root, m05_run_id=b['run_id']); c = c.get('summary', c)
print('M06', c['status'], c['run_id'])
"""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workspace", default=".work/v14_rebuild")
    parser.add_argument("--keep", action="store_true", help="Reuse an existing rebuild if present")
    args = parser.parse_args(argv)
    work = (ROOT / args.workspace).resolve()
    if not str(work).startswith(str((ROOT / ".work").resolve())):
        raise SystemExit("Workspace must be inside .work/")
    existing = sorted(work.glob("data/processed/m06/*/ae_provider_calendar_final.csv"))
    if args.keep and existing:
        print(existing[-1])
        return 0
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(ROOT, work, ignore=IGNORE)
    env = dict(os.environ, PYTHONHASHSEED="0")
    for module in ("src.data.data_ingestion", "src.data.data_validation"):  # M01-M03 command-line entry points
        subprocess.run([sys.executable, "-m", module, "--repo", "."], cwd=work, env=env, check=True,
                       stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, "-c", STAGE_CODE], cwd=work, env=env, check=True)
    built = sorted(work.glob("data/processed/m06/*/ae_provider_calendar_final.csv"))
    if not built:
        raise SystemExit("M06 rebuild produced no dataset")
    print(built[-1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
