"""V1.4: column-by-column M06 reproduction check against the archived dataset.

Usage:
    python scripts/check_m06_reproduction.py                    # latest rebuild, reconstructed archive
    python scripts/check_m06_reproduction.py --archived PATH    # compare with the original archived CSV

The archived comparison source is, in order of preference:
1. ``--archived PATH``: the original file, accepted only if its SHA-256 equals the manifest;
2. otherwise the Windows-equivalent reconstruction of the rebuild, accepted only if its
   SHA-256 equals the manifest (i.e. it *is* the archived byte sequence).
Writes results/v14/reproducibility/m06_reproduction.json and m06_column_comparison.csv.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import reproducibility as rp  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=str(ROOT))
    parser.add_argument("--rebuilt", default=None, help="Rebuilt M06 CSV (default: latest under data/processed/m06)")
    parser.add_argument("--archived", default=None, help="Original archived M06 CSV, if available")
    parser.add_argument("--out", default="results/v14/reproducibility")
    args = parser.parse_args(argv)
    repo = Path(args.repo).resolve()
    manifest = rp.load_manifest(repo)
    expected = manifest["dataset"]["sha256"]
    rebuilt = Path(args.rebuilt) if args.rebuilt else rp.latest_rebuilt_m06(repo)

    reproduction = rp.verify_m06_reproduction(repo, rebuilt)
    if args.archived:
        check = rp.verify_archived_file(args.archived, expected)
        if not check["verified"]:
            raise SystemExit(f"Supplied archived file does not match manifest SHA-256: {check['actual_sha256']}")
        archived_frame = rp.read_csv_as_text(args.archived)
        source = "original_archived_file"
    else:
        data = rp.windows_equivalent_bytes(rebuilt, repo)
        if rp.sha256_bytes(data) != expected:
            raise SystemExit("Reconstruction does not equal the archived bytes; cannot compare")
        archived_frame = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, na_filter=False)
        source = "byte_exact_reconstruction_sha256_verified"
    rebuilt_frame = rp.read_csv_as_text(rebuilt)
    table, summary = rp.compare_columns(archived_frame, rebuilt_frame)
    out = repo / args.out
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "m06_column_comparison.csv", index=False, lineterminator="\n")
    report = {"archived_comparison_source": source, "reproduction": reproduction, "column_summary": summary,
              "archived_canonical_content_sha256": rp.canonical_content_sha256(archived_frame),
              "rebuilt_canonical_content_sha256": rp.canonical_content_sha256(rebuilt_frame),
              "recorded_original_environment": manifest.get("environment"),
              "conclusion": ("serialisation_and_provenance_only" if summary["content_identical"] else "data_difference")}
    report["canonical_content_identical"] = (report["archived_canonical_content_sha256"]
                                             == report["rebuilt_canonical_content_sha256"])
    (out / "m06_reproduction.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("archived_comparison_source", "conclusion", "canonical_content_identical")}, indent=2))
    print(table.groupby("classification").column.apply(list).to_string())
    return 0 if summary["content_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
