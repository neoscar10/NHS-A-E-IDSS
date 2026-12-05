"""V1.4 matched population: identity checks and evidence gating."""
from pathlib import Path

import pandas as pd
import pytest

from src.models import v14_population as vp

ROOT = Path(__file__).resolve().parents[1]


def test_scored_population_counts_are_enforced():
    df = pd.DataFrame({"org_code": ["A"], "target_period": [pd.Timestamp("2026-01-01")], "split": ["test"],
                       "evaluation_eligible": [True], "common_complete": [True]})
    with pytest.raises(ValueError, match="expected 1086"):
        vp.scored(df, "test")


def test_e01_identity_check_detects_population_drift(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/N18_FROZEN_SPEC.json").write_text(
        '{"configurations":[{"experiment":"E01","validation_mae":10.0}]}')
    ok = pd.DataFrame({"type1_origin": [100., 120.], "actual": [110., 110.]})
    assert vp.check_e01_against_frozen_spec(tmp_path, ok)["reconstructed_e01_validation_mae"] == 10.0
    with pytest.raises(ValueError, match="not identical"):
        vp.check_e01_against_frozen_spec(tmp_path, ok.assign(actual=[100., 120.]))


def test_archived_evidence_gate_names_every_required_file(tmp_path):
    archived, status = vp.load_archived_predictions(tmp_path)
    assert archived is None and status["status"] == "blocked_missing_evidence"
    assert set(status["missing_files"]) == set(vp.ARCHIVED_REQUIREMENTS.values())
    assert all(p.startswith("outputs/") for p in status["missing_files"])


def test_real_population_identity_if_rebuild_present():
    found = sorted(ROOT.glob(".work/v14_rebuild/data/processed/m06/*/ae_provider_calendar_final.csv"))
    if not found:
        pytest.skip("No isolated M06 rebuild; run python scripts/rebuild_m06.py")
    from src.utils import reproducibility as rp
    calendar, _ = rp.load_verified_m06_frame(ROOT, found[-1])
    pop = vp.build_matched_population(calendar)
    val, test = vp.scored(pop, "validation"), vp.scored(pop, "test")
    assert vp.check_e01_against_frozen_spec(ROOT, val)["population_identity"].startswith("verified")
    assert len(test) == 1086 and test.target_period.min() == pd.Timestamp("2026-01-01")
