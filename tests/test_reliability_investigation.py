"""N24 interval calibration methods and pre-2026 selection protocol."""
import math

import numpy as np
import pandas as pd
import pytest

from src.models import forecast_reliability as fr
from src.models import reliability_investigation as ri


def frame(months, n=40, scale_err=0.05, seed=1, exp="E01"):
    rng = np.random.default_rng(seed)
    rows = []
    for m in months:
        for i in range(n):
            size = 2000 + 400 * i
            pred = float(size)
            rows.append({"org_code": f"P{i}", "target_period": pd.Timestamp(m), "experiment": exp, "model": exp,
                         "prediction": pred, "actual": float(pred * (1 + rng.normal(0, scale_err))),
                         ri.SIZE_COL: float(size)})
    return pd.DataFrame(rows)


def test_fixed_absolute_matches_frozen_n19_rule():
    pool = frame(pd.date_range("2025-01-01", "2025-11-01", freq="MS"))
    lock = {"configurations": [{"experiment": "E01", "model": "E01"}]}
    n19 = fr.calibrate(pool.rename(columns={"actual": fr.TARGET_COLUMN}), lock)
    for level in ri.LEVELS:
        mine = ri.calibrate(pool, "fixed_absolute", level)["q"]
        assert mine == n19.loc[n19.level.eq(level), "half_width"].iloc[0]


def test_bounds_never_use_outcomes():
    pool = frame(["2025-03-01", "2025-04-01"])
    target = frame(["2026-02-01"], seed=7)
    edges = ri.size_edges(pool[ri.SIZE_COL], 3)
    for method in ri.METHODS:
        cal = ri.calibrate(pool, method, 0.8, edges)
        a = ri.apply(target, method, 0.8, cal, edges)
        b = ri.apply(target.assign(actual=target.actual * 3), method, 0.8, cal, edges)
        np.testing.assert_array_equal(a.lower, b.lower)
        np.testing.assert_array_equal(a.upper, b.upper)
        assert (a.lower <= a.prediction).all() and (a.prediction <= a.upper).all()


def test_relative_and_log_scale_with_forecast():
    pool = frame(["2025-03-01", "2025-04-01"])
    rel = ri.calibrate(pool, "relative", 0.8)
    out = ri.apply(frame(["2026-01-01"]), "relative", 0.8, rel)
    np.testing.assert_allclose(out.relative_width_pct, 200 * rel["q"])   # constant relative width
    lg = ri.calibrate(pool, "log", 0.8)
    out = ri.apply(frame(["2026-01-01"]), "log", 0.8, lg)
    np.testing.assert_allclose(out.upper / out.prediction, math.exp(lg["q"]))
    with pytest.raises(ValueError):
        ri.calibrate(pool.assign(actual=0.0), "log", 0.8)


def test_conformal_rank_and_small_sample_guard():
    assert ri._rank(9, 0.8) == 8
    with pytest.raises(ValueError):
        ri._rank(5, 0.95)


def test_development_selection_ignores_2026():
    val = frame(pd.date_range("2025-01-01", "2025-11-01", freq="MS"))
    with_2026 = pd.concat([val, frame(pd.date_range("2026-01-01", "2026-09-01", freq="MS"), scale_err=0.5, seed=9)])
    a, _ = ri.development_selection(val)
    b, _ = ri.development_selection(with_2026)
    pd.testing.assert_frame_equal(a, b)
    assert a.development_preferred.sum() == 1


def test_envelope_size_association():
    d = frame(["2026-01-01"])
    d["cluster_outside_envelope"] = (d[ri.SIZE_COL] > d[ri.SIZE_COL].quantile(0.8)).astype(int)
    out = ri.envelope_size_association(d)
    assert out["auc_size_predicts_outside"] == 1.0 and out["median_size_outside"] > out["median_size_inside"]
