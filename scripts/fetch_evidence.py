"""V1.4: verify and extract an approved evidence archive into the repository.

    python scripts/fetch_evidence.py --archive idss-evidence-v1.3.tar.gz --sha256 <hash> [--dry-run]

The expected hash comes from evidence/EVIDENCE_RELEASE.json once a release is approved;
``--sha256`` overrides it. Downloading is left to the user (browser or ``gh release download``)
so that no network location is trusted implicitly. Extraction refuses unsafe paths,
unexpected members, hash mismatches and overwrites of differing files.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.evidence_distribution import verify_and_extract  # noqa: E402

RELEASE = ROOT / "evidence/EVIDENCE_RELEASE.json"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archive", required=True)
    parser.add_argument("--sha256", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    expected = args.sha256
    if expected is None:
        release = json.loads(RELEASE.read_text(encoding="utf-8"))
        if not release.get("approved_for_publication") or not release.get("archive_sha256"):
            raise SystemExit("No approved evidence release recorded; pass --sha256 explicitly")
        expected = release["archive_sha256"]
    print(json.dumps(verify_and_extract(args.archive, expected, ROOT, dry_run=args.dry_run), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
