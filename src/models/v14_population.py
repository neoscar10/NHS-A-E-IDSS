"""V1.4: matched evaluation population rebuilt from the content-verified M06 dataset.

The N17/N18 scored populations require ``evaluation_eligible`` and ``common_complete``
(all 24 E06 columns finite). The cluster and transition columns are deterministic
functions of the four raw profile features (they are defined whenever those are), so
completeness of the 13 core + 4 raw columns defines the same rows without loading the
frozen clustering model. Identity with the archived population is checked two ways:

* row counts and providers (1,452 / 121 validation, 1,086 / 121 retrospective);
* the E01 validation MAE recorded in the committed ``docs/N18_FROZEN_SPEC.json``
  (656.4428374655647), which E01 (no fitted parameters) must reproduce exactly.

When the archived N17/N18 predictions are present, ``load_archived_predictions``
verifies them with the unchanged N19 audit and the keys are compared row for row.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import unsupervised_features as u
from src.models import cluster_selection as cs
from src.models.evaluation_splits import assign_chronological_splits
from src.models.feature_engineering import CORE_FEATURE_COLUMNS, TARGET_COLUMN, build_feature_dataset

KEY = ["org_code", "target_period"]
VALIDATION_PROFILE_CUTOFF = pd.Timestamp("2025-10-01")   # as N17 prepare_validation
TEST_PROFILE_CUTOFF = pd.Timestamp("2026-07-01")         # latest origin of the 2026 retrospective
EXPECTED = {"validation": (1452, 121), "test": (1086, 121)}
SIZE_COLUMN = "type1_origin_roll_mean_12"                # trailing 12-month mean, known at decision date
RAW_PROFILE_COLUMNS = list(cs.FEATURES)

ARCHIVED_REQUIREMENTS = {
    "N17 validation predictions": "outputs/models/hybrid_validation/20261129T215757Z_d1d81aec/predictions.csv",
    "N17 metadata": "outputs/models/hybrid_validation/20261129T215757Z_d1d81aec/hybrid_metadata.json",
    "N18 retrospective predictions": "outputs/models/retrospective_test/20261129T222530Z_8b61e0b1/predictions.csv",
    "N18 cohort": "outputs/models/retrospective_test/20261129T222530Z_8b61e0b1/cohort.csv",
    "N18 metadata": "outputs/models/retrospective_test/20261129T222530Z_8b61e0b1/retrospective_metadata.json",
    "N19 prediction intervals": "outputs/models/reliability/20261129T224835Z_d6e32cfb/prediction_intervals.csv",
    "N19 metadata": "outputs/models/reliability/20261129T224835Z_d6e32cfb/reliability_metadata.json",
    "N14 frozen candidates": "outputs/unsupervised/evaluation/20261129T174106Z_3877866b/frozen_candidates.json",
    "N15 selected model": "outputs/unsupervised/selection/20261129T211836Z_aef3e848/selected_model.json",
}


def _profiles(calendar: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    history = calendar.loc[pd.to_datetime(calendar.period).le(cutoff)].copy()
    prof = u.build_operational_profiles(history, cutoff=cutoff)
    prof = prof[["org_code", "origin_period", *RAW_PROFILE_COLUMNS]].copy()
    prof["org_code"] = prof.org_code.astype(str)
    prof["origin_period"] = pd.to_datetime(prof.origin_period)
    return prof


def build_matched_population(calendar: pd.DataFrame) -> pd.DataFrame:
    """Feature rows for 2025 validation and 2026 retrospective targets with matched-cohort flags."""
    calendar = calendar.copy()
    calendar["org_code"] = calendar.org_code.astype(str)
    features = assign_chronological_splits(build_feature_dataset(calendar))
    features["org_code"] = features.org_code.astype(str)
    val_prof = _profiles(calendar, VALIDATION_PROFILE_CUTOFF)
    test_prof = _profiles(calendar, TEST_PROFILE_CUTOFF)
    overlap = val_prof.merge(test_prof, on=["org_code", "origin_period"], suffixes=("_v", "_t"))
    for c in RAW_PROFILE_COLUMNS:  # causal trailing windows: a later cutoff must not change earlier origins
        a, b = overlap[f"{c}_v"].to_numpy(float), overlap[f"{c}_t"].to_numpy(float)
        if not np.allclose(a, b, equal_nan=True, rtol=0, atol=1e-9):
            raise ValueError(f"Profile feature {c} changes with the history cutoff (non-causal)")
    profiles = pd.concat([val_prof, test_prof]).drop_duplicates(["org_code", "origin_period"], keep="first")
    df = features.merge(profiles, on=["org_code", "origin_period"], how="left", validate="many_to_one")
    cols = list(CORE_FEATURE_COLUMNS) + RAW_PROFILE_COLUMNS
    df["common_complete"] = np.isfinite(df[cols].to_numpy(dtype=float, na_value=np.nan)).all(axis=1)
    df["actual"] = df[TARGET_COLUMN].astype(float)
    return df


def scored(df: pd.DataFrame, split: str) -> pd.DataFrame:
    out = df.loc[df.split.eq(split) & df.evaluation_eligible & df.common_complete].copy()
    rows, providers = EXPECTED[split]
    if len(out) != rows or out.org_code.nunique() != providers:
        raise ValueError(f"{split} population {len(out)} rows / {out.org_code.nunique()} providers; expected {rows} / {providers}")
    if out.duplicated(KEY).any():
        raise ValueError("Duplicate provider-month in scored population")
    return out.reset_index(drop=True)


def check_e01_against_frozen_spec(repo: str | Path, validation: pd.DataFrame) -> dict:
    spec = json.loads((Path(repo) / "docs/N18_FROZEN_SPEC.json").read_text(encoding="utf-8"))
    recorded = next(c["validation_mae"] for c in spec["configurations"] if c["experiment"] == "E01")
    observed = float(np.mean(np.abs(validation.type1_origin.astype(float) - validation.actual)))
    if not np.isclose(observed, recorded, rtol=0, atol=1e-9):
        raise ValueError(f"E01 validation MAE {observed} differs from frozen spec {recorded}: population not identical")
    return {"recorded_e01_validation_mae": recorded, "reconstructed_e01_validation_mae": observed,
            "population_identity": "verified_by_exact_e01_mae_and_counts"}


def missing_archived_files(repo: str | Path) -> list[str]:
    return [p for p in ARCHIVED_REQUIREMENTS.values() if not (Path(repo) / p).is_file()]


def load_archived_predictions(repo: str | Path):
    """Return verified (validation, test, lock) archived ML predictions, or (None, blocked-record)."""
    missing = missing_archived_files(repo)
    if missing:
        return None, {"status": "blocked_missing_evidence", "required_files": ARCHIVED_REQUIREMENTS,
                      "missing_files": missing,
                      "action": "Restore outputs/ with scripts/fetch_evidence.py (hash-verified), then rerun."}
    from src.models import forecast_reliability as fr  # imported lazily: heavy, and only with evidence
    val, test, lock, provenance = fr.verify_inputs(Path(repo))
    return (val, test, lock), {"status": "verified", "provenance": provenance}
