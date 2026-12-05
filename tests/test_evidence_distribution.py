"""V1.4: hash-verified evidence packaging and extraction (synthetic repositories only)."""
import io
import json
import tarfile
from pathlib import Path

import pytest

from src.utils import evidence_distribution as ed


def make_repo(root: Path) -> Path:
    (root / "outputs/models/run").mkdir(parents=True)
    (root / "outputs/models/run/predictions.csv").write_text("a,b\n1,2\n")
    (root / "outputs/models/run/meta.json").write_text('{"x": 1}\n')
    (root / "data/processed/m06/r").mkdir(parents=True)
    (root / "data/processed/m06/r/ae_provider_calendar_final.csv").write_text("org_code,period\nA,2022-01-01\n")
    return root


def test_package_then_verify_and_extract_round_trip(tmp_path):
    src = make_repo(tmp_path / "src")
    info = ed.package_evidence(src, tmp_path / "pkg", "evidence-test")
    assert info["approved_for_publication"] is False and info["file_count"] == 3
    inventory = json.loads((tmp_path / "pkg" / ed.INVENTORY_NAME).read_text())
    assert inventory["review_checklist"] and inventory["approved_for_publication"] is False
    dest = tmp_path / "dest"
    dest.mkdir()
    result = ed.verify_and_extract(info["archive"], info["archive_sha256"], dest)
    assert result["verified_members"] == 3 and result["written"] == 3
    assert (dest / "outputs/models/run/predictions.csv").read_text() == "a,b\n1,2\n"
    # idempotent: identical existing files are accepted
    ed.verify_and_extract(info["archive"], info["archive_sha256"], dest)


def test_archive_hash_and_overwrite_protection(tmp_path):
    src = make_repo(tmp_path / "src")
    info = ed.package_evidence(src, tmp_path / "pkg", "e")
    with pytest.raises(ValueError, match="Archive SHA-256 mismatch"):
        ed.verify_and_extract(info["archive"], "0" * 64, tmp_path)
    dest = tmp_path / "dest"
    (dest / "outputs/models/run").mkdir(parents=True)
    (dest / "outputs/models/run/predictions.csv").write_text("different\n")
    with pytest.raises(ValueError, match="refusing to overwrite"):
        ed.verify_and_extract(info["archive"], info["archive_sha256"], dest)


def _archive(tmp_path, members: dict, inventory_files: list) -> tuple[Path, str]:
    path = tmp_path / "bad.tar.gz"
    inv = json.dumps({"files": inventory_files}).encode()
    with tarfile.open(path, "w:gz") as tar:
        for name, data in [(ed.INVENTORY_NAME, inv), *members.items()]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path, ed._file_sha256(path)


def test_rejects_unsafe_or_unexpected_members(tmp_path):
    data = b"x"
    entry = lambda n: {"path": n, "bytes": 1, "sha256": ed._sha256(data)}
    for name in ("../escape.csv", "/abs/outputs/x.csv", "notes/secret.txt"):
        path, digest = _archive(tmp_path, {name: data}, [entry(name)])
        with pytest.raises(ValueError):
            ed.verify_and_extract(path, digest, tmp_path / "dest", dry_run=True)
    path, digest = _archive(tmp_path, {"outputs/a.csv": b"y"}, [entry("outputs/a.csv")])
    with pytest.raises(ValueError, match="Member hash mismatch"):
        ed.verify_and_extract(path, digest, tmp_path / "dest", dry_run=True)
    path, digest = _archive(tmp_path, {"outputs/a.csv": data}, [entry("outputs/a.csv"), entry("outputs/b.csv")])
    with pytest.raises(ValueError, match="differ from the inventory"):
        ed.verify_and_extract(path, digest, tmp_path / "dest", dry_run=True)


def test_package_refuses_to_write_inside_repository(tmp_path):
    src = make_repo(tmp_path / "src")
    with pytest.raises(ValueError, match="outside the repository"):
        ed.package_evidence(src, src / "release", "e")
    ed.package_evidence(src, src / ".work" / "release", "e")   # .work/ is Git-ignored and allowed


def test_missing_roots_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        ed.build_inventory(tmp_path)


def test_release_record_not_published():
    root = Path(__file__).resolve().parents[1]
    release = json.loads((root / "evidence/EVIDENCE_RELEASE.json").read_text())
    assert release["approved_for_publication"] is False and release["archive_sha256"] is None
