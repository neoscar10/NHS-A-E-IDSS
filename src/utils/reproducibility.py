"""V1.4 reproducibility utilities: archived verification vs independent reproduction.

Two questions are kept separate:

1. **Archived verification** - is this the exact file the original research used?
   Answered only by a byte-level SHA-256 match against a recorded fingerprint.
2. **Independent reproduction** - does a fresh rebuild from the committed raw data
   produce the same *content*? Answered by a column-by-column comparison and by a
   canonical content fingerprint that ignores serialisation (line endings) and
   environment-dependent provenance columns.

Investigation result (V1.4, 30 Nov 2026): the archived M06 CSV
(``16500cdc...``, 3,934,248 bytes) was produced on Windows. A Linux rebuild differs
only by (a) CRLF line terminators written by ``DataFrame.to_csv`` on Windows and
(b) the ``source_sha256`` provenance column, which hashes the raw CSVs as checked
out by Git with CRLF conversion. Re-applying both effects to a Linux rebuild
reproduces the archived SHA-256 exactly (see ``windows_equivalent_sha256``).
"""
from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import pandas as pd

M06_NAME = "ae_provider_calendar_final.csv"
M06_KEY = ("org_code", "period")
# Columns whose values legitimately depend on the build environment, not the data.
ENVIRONMENT_DEPENDENT_COLUMNS = ("source_sha256",)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv_as_text(path: str | Path) -> pd.DataFrame:
    """Read every cell as the exact text written, so comparison is not type-coerced."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)


def canonical_content_sha256(frame: pd.DataFrame, key: Iterable[str] = M06_KEY,
                             exclude: Iterable[str] = ENVIRONMENT_DEPENDENT_COLUMNS) -> str:
    """Hash of cell text with LF endings, sorted by key, excluding environment columns."""
    key = list(key)
    keep = [c for c in frame.columns if c not in set(exclude)]
    canon = frame[keep].astype(str).sort_values(key, kind="mergesort").reset_index(drop=True)
    buffer = io.StringIO()
    canon.to_csv(buffer, index=False, lineterminator="\n")
    return sha256_bytes(buffer.getvalue().encode("utf-8"))


@dataclass
class ColumnComparison:
    column: str
    in_archived: bool
    in_rebuilt: bool
    differing_rows: int
    first_difference_key: str | None
    archived_example: str | None
    rebuilt_example: str | None
    classification: str


def compare_columns(archived: pd.DataFrame, rebuilt: pd.DataFrame,
                    key: Iterable[str] = M06_KEY) -> tuple[pd.DataFrame, dict]:
    """Column-by-column comparison of two text frames aligned on a composite key."""
    key = list(key)
    for name, frame in (("archived", archived), ("rebuilt", rebuilt)):
        if frame.duplicated(key).any():
            raise ValueError(f"Duplicate composite key in {name} frame")
    a = archived.set_index(key).sort_index()
    b = rebuilt.set_index(key).sort_index()
    rows_only_archived = a.index.difference(b.index)
    rows_only_rebuilt = b.index.difference(a.index)
    shared = a.index.intersection(b.index)
    out = []
    for column in list(dict.fromkeys(list(archived.columns) + list(rebuilt.columns))):
        if column in key:
            continue
        in_a, in_b = column in a.columns, column in b.columns
        if not (in_a and in_b):
            out.append(ColumnComparison(column, in_a, in_b, len(shared), None, None, None, "missing_column"))
            continue
        left, right = a.loc[shared, column], b.loc[shared, column]
        diff = left.ne(right)
        n = int(diff.sum())
        first = diff[diff].index[0] if n else None
        if n == 0:
            cls = "identical"
        elif column in ENVIRONMENT_DEPENDENT_COLUMNS:
            cls = "environment_dependent_provenance"
        else:
            cls = "data_difference"
        out.append(ColumnComparison(column, True, True, n,
                                    "|".join(map(str, first)) if first is not None else None,
                                    None if first is None else str(left.loc[first]),
                                    None if first is None else str(right.loc[first]), cls))
    table = pd.DataFrame([asdict(c) for c in out])
    summary = {
        "rows_archived": int(len(a)), "rows_rebuilt": int(len(b)),
        "rows_only_in_archived": int(len(rows_only_archived)),
        "rows_only_in_rebuilt": int(len(rows_only_rebuilt)),
        "columns_compared": int(len(table)),
        "identical_columns": int(table.classification.eq("identical").sum()),
        "environment_dependent_columns": table.loc[table.classification.eq("environment_dependent_provenance"), "column"].tolist(),
        "data_difference_columns": table.loc[table.classification.isin(["data_difference", "missing_column"]), "column"].tolist(),
    }
    summary["content_identical"] = bool(not summary["data_difference_columns"]
                                        and not summary["rows_only_in_archived"]
                                        and not summary["rows_only_in_rebuilt"])
    return table, summary


def windows_equivalent_bytes(rebuilt_csv: str | Path, repo: str | Path) -> bytes:
    """Re-apply the two Windows effects to a Linux rebuild of M06.

    (a) replace each ``source_sha256`` with the hash of the same raw file after
        LF->CRLF conversion (Git ``core.autocrlf`` checkout on Windows);
    (b) write CRLF line terminators (pandas ``to_csv`` default on Windows).
    Only those two effects are applied; no data value is touched.
    """
    repo = Path(repo)
    text = Path(rebuilt_csv).read_bytes().decode("utf-8")
    frame = read_csv_as_text(rebuilt_csv)
    sources = frame.loc[frame.source_file.ne(""), ["source_file", "source_sha256"]].drop_duplicates()
    replacements = {}
    for source_file, lf_hash in sources.itertuples(index=False):
        raw = (repo / source_file).read_bytes()
        if sha256_bytes(raw) != lf_hash:
            raise ValueError(f"Raw file does not match its recorded LF hash: {source_file}")
        normalised = raw.replace(b"\r\n", b"\n")
        replacements[lf_hash] = sha256_bytes(normalised.replace(b"\n", b"\r\n"))
    for lf_hash, crlf_hash in replacements.items():
        text = text.replace(lf_hash, crlf_hash)
    if "\r\n" in text:
        raise ValueError("Rebuilt CSV already contains CRLF line endings")
    return text.replace("\n", "\r\n").encode("utf-8")


def windows_equivalent_sha256(rebuilt_csv: str | Path, repo: str | Path) -> str:
    return sha256_bytes(windows_equivalent_bytes(rebuilt_csv, repo))


def load_manifest(repo: str | Path) -> dict:
    return json.loads((Path(repo) / "docs/model_input_manifest.json").read_text(encoding="utf-8"))


def latest_rebuilt_m06(repo: str | Path) -> Path:
    candidates = sorted((Path(repo) / "data/processed/m06").glob(f"*/{M06_NAME}"))
    if not candidates:
        raise FileNotFoundError("No rebuilt M06 dataset under data/processed/m06/*/; run M01-M06 first")
    return candidates[-1]


def verify_archived_file(path: str | Path, expected_sha256: str) -> dict:
    """Archived verification: byte-exact only. No tolerance, no normalisation."""
    actual = sha256_file(path)
    return {"mode": "archived_verification", "path": str(path), "expected_sha256": expected_sha256,
            "actual_sha256": actual, "verified": actual == expected_sha256}


def verify_m06_reproduction(repo: str | Path, rebuilt: str | Path | None = None) -> dict:
    """Independent reproduction of M06 against the recorded manifest.

    Returns a status of ``archived_exact`` (byte-identical),
    ``content_equivalent_windows_serialisation`` (identical once the documented
    Windows effects are applied), or raises if neither holds.
    """
    repo = Path(repo)
    manifest = load_manifest(repo)
    expected = manifest["dataset"]["sha256"]
    rebuilt = Path(rebuilt) if rebuilt else latest_rebuilt_m06(repo)
    direct = sha256_file(rebuilt)
    frame = read_csv_as_text(rebuilt)
    counts = manifest["dataset"]["counts"]
    observed_counts = {"rows": int(len(frame)), "columns": int(frame.shape[1]),
                       "provider_codes": int(frame.org_code.nunique())}
    if any(observed_counts[k] != counts[k] for k in observed_counts):
        raise ValueError(f"Rebuilt M06 counts differ from manifest: {observed_counts}")
    result = {"mode": "independent_reproduction", "rebuilt_path": str(rebuilt.relative_to(repo) if rebuilt.is_relative_to(repo) else rebuilt),
              "manifest_sha256": expected, "rebuilt_sha256": direct,
              "rebuilt_bytes": rebuilt.stat().st_size, "manifest_bytes": manifest["dataset"]["bytes"],
              "canonical_content_sha256": canonical_content_sha256(frame), **observed_counts}
    if direct == expected:
        result["status"] = "archived_exact"
        return result
    equivalent = windows_equivalent_sha256(rebuilt, repo)
    result["windows_equivalent_sha256"] = equivalent
    if equivalent != expected:
        raise ValueError("Rebuilt M06 is neither byte-identical nor Windows-serialisation equivalent to the manifest")
    result["status"] = "content_equivalent_windows_serialisation"
    result["explanation"] = ("Byte difference fully explained by CRLF line terminators and CRLF-checkout "
                             "hashes in source_sha256; all analytical columns identical.")
    return result


def load_verified_m06_frame(repo: str | Path, rebuilt: str | Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Typed M06 calendar for V1.4 analyses, accepted only after reproduction check."""
    repo = Path(repo)
    rebuilt = Path(rebuilt) if rebuilt else latest_rebuilt_m06(repo)
    status = verify_m06_reproduction(repo, rebuilt)
    frame = pd.read_csv(rebuilt, dtype={"org_code": str}, parse_dates=["period"])
    return frame, status
