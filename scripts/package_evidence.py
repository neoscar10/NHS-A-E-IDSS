"""V1.4: package the Git-ignored evidence (outputs/, data/processed/m06/) for review. Never uploads.

Run on the machine that holds the original evidence:
    python scripts/package_evidence.py --label idss-evidence-v1.3 --out ../idss-evidence
Then review EVIDENCE_INVENTORY.json (file list, warnings, checklist) before any publication.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.evidence_distribution import package_evidence  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", required=True, help="Directory outside the repository (or under .work/)")
    parser.add_argument("--roots", nargs="+", default=["outputs", "data/processed/m06"])
    args = parser.parse_args(argv)
    result = package_evidence(ROOT, args.out, args.label, tuple(args.roots))
    print(json.dumps(result, indent=2))
    print("\nNOT PUBLISHED. Review EVIDENCE_INVENTORY.json and the checklist before any release.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
