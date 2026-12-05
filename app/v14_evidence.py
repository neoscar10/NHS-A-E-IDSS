"""Hash-verified loader for committed V1.4 results (results/v14/*). Never substitutes values."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

STAGES = {"benchmarks": "Calendar-adjusted benchmarks",
          "n24_reliability": "N24 reliability investigation",
          "n25_decision_population": "N25 population decision evaluation"}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_stage(repo: str | Path, stage: str) -> dict:
    root = Path(repo) / "results/v14" / stage
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    hashes = meta.get("sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError(f"{stage}: metadata lists no result fingerprints")
    tables = {}
    for name, digest in hashes.items():
        path = root / name
        if Path(name).name != name or not name.endswith(".csv"):
            raise ValueError(f"{stage}: unexpected result entry {name}")
        if _sha(path) != digest:
            raise ValueError(f"{stage}: fingerprint mismatch for {name}")
        tables[name[:-4]] = pd.read_csv(path)
    return {"metadata": meta, "tables": tables}


def load_all(repo: str | Path) -> dict:
    return {stage: load_stage(repo, stage) for stage in STAGES}


def reproducibility(repo: str | Path) -> dict:
    return json.loads((Path(repo) / "results/v14/reproducibility/m06_reproduction.json").read_text(encoding="utf-8"))
