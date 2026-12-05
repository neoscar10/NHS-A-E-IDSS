"""V1.4: archived verification vs independent reproduction (synthetic + optional real rebuild)."""
from pathlib import Path
import hashlib
import io

import pandas as pd
import pytest

from src.utils import reproducibility as rp

ROOT = Path(__file__).resolve().parents[1]


def frame():
    return pd.DataFrame({"org_code": ["B", "A"], "period": ["2022-01-01", "2022-01-01"],
                         "type1_attendances": ["10", "20"], "source_file": ["data/raw/a.csv"] * 2,
                         "source_sha256": ["x" * 64] * 2})


def test_canonical_hash_ignores_order_line_endings_and_environment_columns():
    a = frame()
    b = a.iloc[::-1].copy()
    b["source_sha256"] = "y" * 64
    assert rp.canonical_content_sha256(a) == rp.canonical_content_sha256(b)
    c = a.copy()
    c.loc[0, "type1_attendances"] = "11"
    assert rp.canonical_content_sha256(a) != rp.canonical_content_sha256(c)


def test_compare_columns_classifies_differences():
    a, b = frame(), frame()
    b["source_sha256"] = "z" * 64
    table, summary = rp.compare_columns(a, b)
    cls = dict(zip(table.column, table.classification))
    assert cls["source_sha256"] == "environment_dependent_provenance"
    assert cls["type1_attendances"] == "identical"
    assert summary["content_identical"]
    b.loc[1, "type1_attendances"] = "99"
    table, summary = rp.compare_columns(a, b)
    assert summary["data_difference_columns"] == ["type1_attendances"] and not summary["content_identical"]
    _, summary = rp.compare_columns(a, b.iloc[:1])
    assert summary["rows_only_in_archived"] == 1 and not summary["content_identical"]
    with pytest.raises(ValueError, match="Duplicate"):
        rp.compare_columns(pd.concat([a, a]), b)


def test_windows_equivalent_bytes_applies_only_documented_effects(tmp_path):
    raw = b"col\n1\n2\n"
    (tmp_path / "data/raw").mkdir(parents=True)
    (tmp_path / "data/raw/a.csv").write_bytes(raw)
    lf = hashlib.sha256(raw).hexdigest()
    crlf = hashlib.sha256(raw.replace(b"\n", b"\r\n")).hexdigest()
    rebuilt = tmp_path / "m06.csv"
    rebuilt.write_bytes(f"org_code,period,value,source_file,source_sha256\nA,2022-01-01,5,data/raw/a.csv,{lf}\n".encode())
    out = rp.windows_equivalent_bytes(rebuilt, tmp_path)
    assert out == f"org_code,period,value,source_file,source_sha256\r\nA,2022-01-01,5,data/raw/a.csv,{crlf}\r\n".encode()
    (tmp_path / "data/raw/a.csv").write_bytes(b"changed\n")
    with pytest.raises(ValueError, match="does not match"):
        rp.windows_equivalent_bytes(rebuilt, tmp_path)


def test_archived_verification_is_byte_exact(tmp_path):
    path = tmp_path / "x.csv"
    path.write_bytes(b"a\n1\n")
    good = hashlib.sha256(b"a\n1\n").hexdigest()
    assert rp.verify_archived_file(path, good)["verified"]
    path.write_bytes(b"a\r\n1\r\n")   # same content, different bytes: archived verification must fail
    assert not rp.verify_archived_file(path, good)["verified"]


def _rebuilt():
    found = sorted(ROOT.glob(".work/v14_rebuild/data/processed/m06/*/ae_provider_calendar_final.csv"))
    return found[-1] if found else None


def test_real_m06_rebuild_reproduces_archived_hash_if_present():
    rebuilt = _rebuilt()
    if rebuilt is None:
        pytest.skip("No isolated M06 rebuild; run python scripts/rebuild_m06.py")
    result = rp.verify_m06_reproduction(ROOT, rebuilt)
    assert result["status"] in {"archived_exact", "content_equivalent_windows_serialisation"}
    expected = rp.load_manifest(ROOT)["dataset"]["sha256"]
    data = rp.windows_equivalent_bytes(rebuilt, ROOT) if result["status"] != "archived_exact" else rebuilt.read_bytes()
    assert hashlib.sha256(data).hexdigest() == expected
    archived = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, na_filter=False)
    _, summary = rp.compare_columns(archived, rp.read_csv_as_text(rebuilt))
    assert summary["content_identical"] and summary["data_difference_columns"] == []
