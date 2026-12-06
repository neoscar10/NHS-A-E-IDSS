"""V1.4 calendar-adjusted benchmarks and paired provider-block bootstrap."""
import numpy as np
import pandas as pd
import pytest

from src.models import calendar_benchmarks as cb


def rows():
    # Target March 2026 (31 days), origin January 2026 (31), lags Dec 2025 (31), Nov 2025 (30)
    return pd.DataFrame({"org_code": ["A", "B"], "origin_period": pd.to_datetime(["2026-01-01", "2025-12-01"]),
                         "target_period": pd.to_datetime(["2026-03-01", "2026-02-01"]), "split": "test",
                         "actual": [3100., 2800.], "type1_origin_roll_mean_12": [3000., 3000.],
                         "type1_origin": [3100., 3100.], "type1_origin_lag_1": [3100., 3000.],
                         "type1_origin_lag_2": [3000., 3100.]})


def test_formulas_use_only_published_inputs():
    r = rows()
    assert cb.predict(r, "E01").tolist() == [3100., 3100.]
    # B: origin Dec (31 days) -> Feb (28 days)
    assert cb.predict(r, "E01b").round(6).tolist() == [3100., round(3100 / 31 * 28, 6)]
    e01c_a = (3100 / 31 + 3100 / 31 + 3000 / 30) / 3 * 31
    e01c_b = (3100 / 31 + 3000 / 30 + 3100 / 31) / 3 * 28
    np.testing.assert_allclose(cb.predict(r, "E01c"), [e01c_a, e01c_b])
    r.loc[0, "type1_origin_lag_2"] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        cb.predict(r, "E01c")


def test_labels_mark_new_benchmarks_retrospective():
    p = cb.benchmark_predictions(rows())
    flags = p.drop_duplicates("experiment").set_index("experiment").retrospectively_introduced.to_dict()
    assert flags == {"E01": False, "E01b": True, "E01c": True}


def test_metrics_definitions():
    m = cb.metrics([100, 200], [110, 180])
    assert m["mae"] == 15 and m["bias"] == -5 and round(m["wape_pct"], 6) == 10.0
    assert round(m["rmse"], 6) == round(np.sqrt((100 + 400) / 2), 6)


def synthetic(n_providers=30, months=6, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for p in range(n_providers):
        for m in range(months):
            y = 1000 + 50 * p
            for exp, noise in (("good", 10), ("bad", 60)):
                out.append({"org_code": f"P{p}", "target_period": pd.Timestamp("2026-01-01") + pd.DateOffset(months=m),
                            "experiment": exp, "actual": float(y), "prediction": float(y + rng.normal(0, noise))})
    return pd.DataFrame(out)


def test_bootstrap_identical_models_and_clear_winner():
    d = synthetic()
    same = d.loc[d.experiment.eq("good")]
    twin = pd.concat([same, same.assign(experiment="twin")])
    r = cb.paired_provider_bootstrap(twin, "good", "twin", replicates=200)
    assert r["mae_diff"] == 0 and r["mae_diff_ci_low"] == 0 and r["mae_diff_ci_high"] == 0
    r = cb.paired_provider_bootstrap(d, "good", "bad", replicates=500)
    assert r["mae_diff"] < 0 and r["mae_diff_ci_high"] < 0 and r["mae_ci_excludes_zero"]
    assert r["providers"] == 30 and r["rows"] == 180
    again = cb.paired_provider_bootstrap(d, "good", "bad", replicates=500)
    assert again == r   # fixed seed: reproducible


def test_bootstrap_requires_paired_rows():
    d = synthetic()
    d = d.drop(d.index[(d.experiment == "bad")][:1])
    with pytest.raises(ValueError, match="Unpaired"):
        cb.paired_provider_bootstrap(d, "good", "bad", replicates=10)
