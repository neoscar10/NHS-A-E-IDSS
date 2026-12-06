"""Leakage-safe operational feature contract and development preprocessing.

Notebook 11 fits candidate transforms only; it never fits clusters or inspects
validation/test distributions. Later callers must explicitly request history
through the permissible origin and use transform_profiles without refitting.
"""
from __future__ import annotations

from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4
import hashlib
import json
import platform

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, RobustScaler

from src.data.cohort_selection import load_accepted_m06
from src.data import unsupervised_exploration as exploration

KEY = tuple(exploration.KEY)
FEATURES = exploration.FEATURES
DEVELOPMENT_END = exploration.DEVELOPMENT_END
PRIMARY = "FS03-R"
FEATURE_SETS = {
    **exploration.FEATURE_SETS,
    "FS02-R": (FEATURES[1], FEATURES[2], FEATURES[4]),
    "FS03-R": (FEATURES[0], FEATURES[1], FEATURES[2], FEATURES[4]),
    "FS04-R": (FEATURES[0], FEATURES[1], FEATURES[2], *FEATURES[4:]),
}
PREPROCESSORS = ("P01", "P02", "P03")
COMMON = "FS04"
EXPECTED_SHA = "16500cdcd05cb1cd4cac4e8b6b973c5586770696c2cf115f5157b9051a146aef"
EXPECTED_DEVELOPMENT = 2695
EXPECTED_PRESSURE = 2457


def _keys(profiles: pd.DataFrame) -> pd.Series:
    if not set(KEY).issubset(profiles.columns):
        raise ValueError("Missing provider-origin keys")
    dates = pd.to_datetime(profiles["origin_period"], errors="raise")
    codes = profiles["org_code"].astype("string")
    if dates.isna().any() or not dates.eq(dates.dt.to_period("M").dt.to_timestamp()).all():
        raise ValueError("Invalid origin month")
    if codes.isna().any() or codes.str.strip().eq("").any() or codes.str.strip().str.upper().eq("TOTAL").any():
        raise ValueError("Invalid provider key")
    if pd.DataFrame({"org_code": codes, "origin_period": dates}).duplicated().any():
        raise ValueError("Duplicate provider-origin key")
    return dates


def build_operational_profiles(panel: pd.DataFrame, *, cutoff=DEVELOPMENT_END) -> pd.DataFrame:
    """Use the same N10 formulas for any explicit as-of origin cutoff."""
    history = exploration.prepare_history(panel, cutoff)
    profiles = exploration.build_profiles(history, cutoff=cutoff)
    dates = _keys(profiles)
    profiles["origin_period"] = dates
    profiles["target_period"] = dates + pd.DateOffset(months=2)
    profiles["decision_date"] = profiles["target_period"] - pd.Timedelta(days=1)
    return profiles


def _matrix(profiles: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set: {feature_set}")
    cols = list(FEATURE_SETS[feature_set])
    missing = set(cols) - set(profiles.columns)
    if missing:
        raise ValueError(f"Missing feature columns: {sorted(missing)}")
    values = profiles[cols].apply(pd.to_numeric, errors="raise").astype(float)
    if np.isinf(values.to_numpy()).any():
        raise ValueError("Infinite feature values")
    return values


def complete_mask(profiles: pd.DataFrame, feature_set: str, population="native") -> pd.Series:
    """Common pressure population is based on all eight original descriptors."""
    mask = _matrix(profiles, feature_set).notna().all(axis=1)
    if population == "common":
        mask = mask & _matrix(profiles, COMMON).notna().all(axis=1)
    elif population != "native":
        raise ValueError("Population must be native or common")
    return mask


def log_demand(values: pd.DataFrame) -> pd.DataFrame:
    """Fixed, zero-safe transformations; no learned parameters.

    Natural log1p of daily attendances and of CV expressed as percent.
    The CV unit choice is explicit because log1p of a small fraction is
    nearly linear. Other features, including signed trends, are unchanged.
    """
    result = values.copy()
    for col, multiplier in ((FEATURES[0], 1.0), (FEATURES[1], 100.0)):
        if col in result:
            if result[col].lt(0).any():
                raise ValueError(f"Negative value in non-negative feature: {col}")
            result[col] = np.log1p(result[col] * multiplier)
    return result


def make_preprocessor(method: str) -> Pipeline:
    if method == "P01":
        return Pipeline([("scale", StandardScaler())])
    if method == "P02":
        return Pipeline([
            ("log", FunctionTransformer(log_demand, validate=False)),
            ("scale", StandardScaler()),
        ])
    if method == "P03":
        return Pipeline([("scale", RobustScaler(quantile_range=(25., 75.)))])
    raise ValueError(f"Unknown preprocessing method: {method}")


def fit_preprocessor(profiles: pd.DataFrame, feature_set: str, method: str,
                     *, population="native") -> dict:
    """Fail closed if any supplied origin exceeds the development cutoff."""
    dates = _keys(profiles)
    if profiles.empty or dates.gt(DEVELOPMENT_END).any():
        raise ValueError("Fit requires development-only origins through 2024-09-01")
    mask = complete_mask(profiles, feature_set, population)
    values = _matrix(profiles, feature_set).loc[mask]
    if len(values) < 2:
        raise ValueError("Insufficient complete development profiles")
    pipeline = make_preprocessor(method)
    pipeline.fit(values)
    scaler = pipeline.named_steps["scale"]
    centre = scaler.center_ if method == "P03" else scaler.mean_
    return {
        "feature_set": feature_set, "method": method, "population": population,
        "pipeline": pipeline, "columns": tuple(values.columns),
        "fit_rows": len(values), "fit_providers": int(profiles.loc[mask, "org_code"].nunique()),
        "fit_start": dates.loc[mask].min().date().isoformat(),
        "fit_end": dates.loc[mask].max().date().isoformat(),
        "fit_keys_sha256": hashlib.sha256(
            profiles.loc[mask, list(KEY)].sort_values(list(KEY)).to_csv(index=False).encode("utf-8")
        ).hexdigest(),
        "centre": centre.tolist(), "scale": scaler.scale_.tolist(),
        "constant_features": values.columns[values.nunique().le(1)].tolist(),
    }


def transform_profiles(profiles: pd.DataFrame, fitted: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply frozen transform; return complete keyed matrix and all-row ledger."""
    dates = _keys(profiles)
    feature_set, population = fitted["feature_set"], fitted["population"]
    values = _matrix(profiles, feature_set)
    if tuple(values.columns) != tuple(fitted["columns"]):
        raise ValueError("Unexpected predictor order")
    mask = complete_mask(profiles, feature_set, population)
    ledger = profiles.loc[:, list(KEY)].copy().reset_index(drop=True)
    ledger["origin_period"] = dates.to_numpy()
    ledger["included"] = mask.to_numpy()
    ledger["reason"] = np.where(mask, "complete", np.where(
        values.notna().all(axis=1), "outside_common_population", "missing_features"))
    keys = ledger.loc[ledger["included"], list(KEY)].reset_index(drop=True)
    if len(keys):
        data = fitted["pipeline"].transform(values.loc[mask])
        if not np.isfinite(data).all():
            raise ValueError("Non-finite transformed matrix")
    else:
        data = np.empty((0, len(values.columns)))
    matrix = pd.concat([keys, pd.DataFrame(data, columns=values.columns)], axis=1)
    return matrix, ledger


def build_development(repo: Path) -> tuple[pd.DataFrame, dict]:
    panel, manifest = load_accepted_m06(repo)
    profiles = build_operational_profiles(panel)
    if manifest["dataset"]["sha256"] == EXPECTED_SHA:
        if len(profiles) != EXPECTED_DEVELOPMENT or profiles["org_code"].nunique() != 124:
            raise ValueError("Notebook 10 population parity failed")
        if int(complete_mask(profiles, COMMON).sum()) != EXPECTED_PRESSURE:
            raise ValueError("Notebook 10 pressure coverage parity failed")
        rho = profiles[list(FEATURES)].corr(method="spearman").loc[FEATURES[2], FEATURES[3]]
        if not np.isclose(rho, 0.875474, atol=1e-6, rtol=0):
            raise ValueError("Notebook 10 redundancy parity failed")
    return profiles, manifest


def run_preprocessing(profiles: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Fit all native and common configurations independently on development."""
    results, records = {}, []
    for feature_set in FEATURE_SETS:
        for population in ("native", "common"):
            for method in PREPROCESSORS:
                key = f"{feature_set}_{population}_{method}"
                fitted = fit_preprocessor(profiles, feature_set, method, population=population)
                matrix, ledger = transform_profiles(profiles, fitted)
                results[key] = {"fitted": fitted, "matrix": matrix, "ledger": ledger}
                records.append({
                    "configuration": key, "feature_set": feature_set, "population": population,
                    "method": method, "features": len(fitted["columns"]), "fit_rows": fitted["fit_rows"],
                    "excluded_rows": len(ledger) - len(matrix), "fit_providers": fitted["fit_providers"],
                    "fit_end": fitted["fit_end"], "constant_features": ", ".join(fitted["constant_features"]),
                })
    return pd.DataFrame(records), results


def export_preprocessing(repo: Path, profiles: pd.DataFrame, summary: pd.DataFrame,
                         results: dict, manifest: dict) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = Path(repo) / "outputs/unsupervised/features" / f"{stamp}_{uuid4().hex[:8]}"
    dest.mkdir(parents=True, exist_ok=False)
    profiles.to_csv(dest / "development_profiles.csv", index=False)
    summary.to_csv(dest / "configuration_summary.csv", index=False)
    configs = {}
    for key, result in results.items():
        path = dest / key
        path.mkdir()
        result["matrix"].to_csv(path / "matrix.csv", index=False)
        result["ledger"].to_csv(path / "eligibility.csv", index=False)
        fitted = result["fitted"]
        joblib.dump(fitted, path / "preprocessor.joblib")
        configs[key] = {k: v for k, v in fitted.items() if k != "pipeline"}
    hashes = {p.relative_to(dest).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(dest.rglob("*")) if p.is_file()}
    metadata = {
        "schema_version": "1.0", "scope": "development_only_preprocessing",
        "source_m06_sha256": manifest["dataset"]["sha256"],
        "source_m06_run_id": manifest["provenance"]["m06_run_id"],
        "development_end": DEVELOPMENT_END.date().isoformat(),
        "primary_feature_set": PRIMARY, "feature_sets": {k: list(v) for k,v in FEATURE_SETS.items()},
        "source_module_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in (Path(__file__), Path(exploration.__file__))},
        "packages": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "joblib")},
        "python": platform.python_version(), "configurations": configs,
        "cluster_fitted": False, "validation_or_test_transformed": False,
        "sha256": hashes,
    }
    (dest / "feature_contract.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return dest


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args()
    profiles, manifest = build_development(args.repo)
    summary, results = run_preprocessing(profiles)
    print(summary.to_string(index=False))
    print("Evidence:", export_preprocessing(args.repo, profiles, summary, results, manifest))


if __name__ == "__main__":
    main()
