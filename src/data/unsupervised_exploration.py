"""Development-only exploratory profiling of the accepted M06 provider calendar.

No clustering, target labels, fitted transforms or held-out observations are used.
The eight candidate descriptors are exploratory and not a frozen feature contract.
"""
from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import platform
from importlib.metadata import version
from uuid import uuid4

import numpy as np
import pandas as pd

from src.data.cohort_selection import load_accepted_m06

# Associated target month <= November 2024; origin = target - 2 months.
DEVELOPMENT_END = pd.Timestamp("2024-09-01")
HISTORY_MONTHS = 12
ATT = "type1_attendances"
ADM = "type1_emergency_admissions"
BREACH = "type1_over_4hrs"
KEY = ["org_code", "origin_period"]
CRS_CODES = frozenset(
    "R0D RC9 RDU RFR RGR RGT RHU RK9 RNQ RQM RVW RX1 RXF RYJ".split()
)
# Within the frozen Jan 2022–Sep 2026 extract. See FEATURE_ENGINEERING.md.
CRS_END = pd.Timestamp("2023-05-01")
FEATURES = (
    "mean_daily_attendance_12m", "attendance_cv_12m",
    "recent_demand_ratio", "demand_trend_12m", "admission_rate_12m",
    "breach_rate_12m", "breach_rate_change", "breach_rate_variability",
)
FEATURE_SETS = {
    "FS01": FEATURES[:1],
    "FS02": FEATURES[1:5],
    "FS03": FEATURES[:5],
    "FS04": FEATURES,
}
REQUIRED = ("org_code", "period", "is_observed", "type1_candidate", ATT, ADM, BREACH)


def prepare_history(panel: pd.DataFrame, cutoff) -> pd.DataFrame:
    """Copy only rows through an explicit origin cutoff and validate the calendar."""
    missing = set(REQUIRED) - set(panel.columns)
    if missing:
        raise ValueError(f"Missing M06 columns: {sorted(missing)}")
    cutoff = pd.Timestamp(cutoff)
    if pd.isna(cutoff) or cutoff != cutoff.to_period("M").to_timestamp():
        raise ValueError("Cutoff must be a valid month start.")
    dates = pd.to_datetime(panel["period"], errors="raise")
    if dates.isna().any():
        raise ValueError("Missing period")
    dev = panel.loc[dates.le(cutoff), list(REQUIRED)].copy()
    dev["period"] = dates.loc[dev.index]
    if dev.empty:
        raise ValueError("Empty development calendar")
    if not dev["period"].eq(dev["period"].dt.to_period("M").dt.to_timestamp()).all():
        raise ValueError("Calendar dates must be month starts")
    if dev["org_code"].isna().any() or dev["org_code"].astype(str).str.strip().eq("").any():
        raise ValueError("Missing provider code")
    if dev["org_code"].astype(str).str.strip().str.upper().eq("TOTAL").any():
        raise ValueError("National totals are not provider rows")
    if dev.duplicated(["org_code", "period"]).any():
        raise ValueError("Duplicate provider-month key")
    for col in ("is_observed", "type1_candidate"):
        if dev[col].isna().any() or not pd.api.types.is_bool_dtype(dev[col]):
            raise ValueError(f"{col} must be a non-null boolean")
    for col in (ATT, ADM, BREACH):
        dev[col] = pd.to_numeric(dev[col], errors="raise").astype(float)
        observed = dev.loc[dev["is_observed"], col]
        if not np.isfinite(observed).all() or observed.lt(0).any() or not observed.mod(1).eq(0).all():
            raise ValueError(f"Invalid observed monthly count: {col}")
        if dev.loc[~dev["is_observed"], col].notna().any():
            raise ValueError(f"Absent observation contains a count: {col}")
    dev = dev.sort_values(["org_code", "period"]).reset_index(drop=True)
    for code, group in dev.groupby("org_code", sort=False):
        expected = pd.date_range(group["period"].min(), group["period"].max(), freq="MS")
        if not pd.DatetimeIndex(group["period"]).equals(expected):
            raise ValueError(f"Non-contiguous calendar for {code}; absent months must be explicit")
    dev["daily_attendance"] = dev[ATT] / dev["period"].dt.days_in_month
    dev["crs_exempt"] = (
        dev["is_observed"] & dev["org_code"].isin(CRS_CODES) & dev["period"].le(CRS_END)
    )
    positive = dev["is_observed"] & dev[ATT].gt(0)
    dev["admission_valid"] = positive & dev[ADM].le(dev[ATT])
    dev["pressure_valid"] = positive & ~dev["crs_exempt"] & dev[BREACH].le(dev[ATT])
    dev["monthly_admission_rate"] = (dev[ADM] / dev[ATT]).where(dev["admission_valid"])
    dev["monthly_breach_rate"] = (dev[BREACH] / dev[ATT]).where(dev["pressure_valid"])
    return dev


def _weighted_rate(window: pd.DataFrame, numerator: str, valid: str) -> float:
    """Require all monthly denominators and numerators to be valid."""
    if not window[valid].all():
        return np.nan
    denom = window[ATT].sum()
    return float(window[numerator].sum() / denom) if denom > 0 else np.nan


def prepare_development(panel: pd.DataFrame, cutoff=DEVELOPMENT_END) -> pd.DataFrame:
    """Preserve the strict notebook 10 exploration cutoff."""
    cutoff = pd.Timestamp(cutoff)
    if pd.isna(cutoff) or cutoff > DEVELOPMENT_END:
        raise ValueError("Cutoff must be no later than 2024-09-01.")
    return prepare_history(panel, cutoff)


def build_profiles(dev: pd.DataFrame, *, cutoff=DEVELOPMENT_END) -> pd.DataFrame:
    """One descriptive row per eligible origin; trailing 12 calendar months inclusive."""
    cutoff = pd.Timestamp(cutoff)
    if dev["period"].gt(cutoff).any():
        raise ValueError("Profile history exceeds explicit cutoff")
    rows = []
    for code, group in dev.groupby("org_code", sort=False):
        group = group.reset_index(drop=True)
        for i in range(len(group)):
            window = group.iloc[max(0, i - HISTORY_MONTHS + 1):i + 1]
            eligible = (
                len(window) == HISTORY_MONTHS
                and bool(window["is_observed"].all())
                and bool(window[ATT].gt(0).any())
            )
            if eligible != bool(group.loc[i, "type1_candidate"]):
                raise ValueError(f"Eligibility mismatch: {code}, {group.loc[i, 'period']}")
            if not eligible:
                continue
            daily = window["daily_attendance"].to_numpy(dtype=float)
            mean = daily.mean()
            slope = np.polyfit(np.arange(HISTORY_MONTHS, dtype=float), daily, 1)[0]
            admission = _weighted_rate(window, ADM, "admission_valid")
            breach = _weighted_rate(window, BREACH, "pressure_valid")
            recent_breach = _weighted_rate(window.tail(3), BREACH, "pressure_valid")
            rows.append({
                "org_code": str(code), "origin_period": group.loc[i, "period"],
                "history_start": window["period"].iloc[0],
                "pressure_valid_months": int(window["pressure_valid"].sum()),
                "admission_valid_months": int(window["admission_valid"].sum()),
                "crs_exempt_months": int(window["crs_exempt"].sum()),
                "mean_daily_attendance_12m": float(mean),
                "attendance_cv_12m": float(daily.std(ddof=0) / mean),
                "recent_demand_ratio": float(daily[-3:].mean() / mean),
                "demand_trend_12m": float(slope / mean),
                "admission_rate_12m": admission,
                "breach_rate_12m": breach,
                "breach_rate_change": recent_breach - breach,
                "breach_rate_variability": (
                    float(window["monthly_breach_rate"].std(ddof=0))
                    if window["pressure_valid"].all() else np.nan
                ),
            })
    if not rows:
        raise ValueError("No eligible origins in development calendar")
    profiles = pd.DataFrame(rows).sort_values(KEY).reset_index(drop=True)
    if profiles.duplicated(KEY).any() or profiles["origin_period"].gt(cutoff).any():
        raise ValueError("Invalid exploration profile keys or period")
    return profiles


def explore(panel: pd.DataFrame, cutoff=DEVELOPMENT_END) -> dict:
    """Return bounded, inspectable exploratory tables; do not fit any model."""
    dev = prepare_development(panel, cutoff)
    profiles = build_profiles(dev, cutoff=cutoff)
    observed = dev.loc[dev["is_observed"]]
    quality = pd.DataFrame([
        ("Calendar rows", len(dev)), ("Observed rows", len(observed)),
        ("Absent rows", int((~dev["is_observed"]).sum())),
        ("Reported zero Type 1", int(observed[ATT].eq(0).sum())),
        ("Observed CRS-exempt months", int(dev["crs_exempt"].sum())),
        ("Exempt months with non-zero breach counts", int((dev["crs_exempt"] & dev[BREACH].gt(0)).sum())),
        ("Positive attendance with admissions > attendance", int((observed[ATT].gt(0) & observed[ADM].gt(observed[ATT])).sum())),
        ("Positive attendance with breaches > attendance (non-exempt)", int((observed[ATT].gt(0) & ~observed["crs_exempt"] & observed[BREACH].gt(observed[ATT])).sum())),
        ("Eligible origins", len(profiles)),
        ("Eligible provider codes", profiles["org_code"].nunique()),
        ("Origins with an exempt month in trailing window", int(profiles["crs_exempt_months"].gt(0).sum())),
    ], columns=["check", "count"])
    values = profiles.loc[:, list(FEATURES)]
    statistics = values.describe(percentiles=[.05, .25, .5, .75, .95]).T
    statistics["missing"] = values.isna().sum()
    statistics["missing_pct"] = values.isna().mean() * 100
    statistics["skew"] = values.skew()
    statistics.index.name = "feature"
    coverage = []
    for name, cols in FEATURE_SETS.items():
        complete = profiles[list(cols)].notna().all(axis=1)
        coverage.append({
            "feature_set": name, "features": len(cols),
            "complete_origins": int(complete.sum()),
            "excluded_origins": int((~complete).sum()),
            "complete_providers": int(profiles.loc[complete, "org_code"].nunique()),
        })
    monthly = profiles.groupby("origin_period").agg(
        eligible_origins=("org_code", "size"),
        complete_pressure=("breach_rate_12m", "count"),
        mean_daily_attendance=("mean_daily_attendance_12m", "median"),
    )
    monthly["pressure_coverage_pct"] = 100 * monthly["complete_pressure"] / monthly["eligible_origins"]
    # Pearson + Spearman, plus pairwise denominators to expose differing coverage.
    valid = values.notna().astype("int64")
    pair_counts = valid.T @ valid
    return {
        "quality": quality, "profiles": profiles, "statistics": statistics,
        "coverage": pd.DataFrame(coverage), "monthly": monthly,
        "pearson": values.corr(method="pearson"), "spearman": values.corr(method="spearman"),
        "pair_counts": pair_counts,
    }


def load_exploration(repo: Path) -> tuple[dict, dict]:
    panel, manifest = load_accepted_m06(repo)
    return explore(panel), manifest


def export_exploration(repo: Path, tables: dict, manifest: dict) -> Path:
    """Create a unique, ignored evidence directory; no input is modified."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = Path(repo) / "outputs/unsupervised/exploration" / f"{stamp}_{uuid4().hex[:8]}"
    dest.mkdir(parents=True, exist_ok=False)
    outputs = {}
    for name, frame in tables.items():
        path = dest / f"{name}.csv"
        frame.to_csv(path, index=name in {"statistics", "monthly", "pearson", "spearman", "pair_counts"})
        outputs[path.name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "rows": len(frame)}
    meta = {
        "scope": "development_only_exploration",
        "origin_cutoff": DEVELOPMENT_END.date().isoformat(),
        "history_months": HISTORY_MONTHS,
        "source_m06_run_id": manifest["provenance"]["m06_run_id"],
        "source_m06_sha256": manifest["dataset"]["sha256"],
        "source_manifest": "docs/model_input_manifest.json",
        "module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("numpy", "pandas", "matplotlib")},
        "feature_sets": {k: list(v) for k, v in FEATURE_SETS.items()},
        "crs_codes": sorted(CRS_CODES), "crs_end_inclusive": CRS_END.date().isoformat(),
        "model_fitted": False, "validation_or_test_explored": False,
        "outputs": outputs,
    }
    (dest / "exploration_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return dest
