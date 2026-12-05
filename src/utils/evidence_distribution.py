"""V1.4: hash-verified packaging and retrieval of the Git-ignored research evidence.

Packaging runs on the machine that holds the original ``outputs/`` tree. It never
uploads anything: it writes an archive, a per-file SHA-256 inventory and a review
checklist, with ``approved_for_publication`` set to false. Publishing the archive
(e.g. as a GitHub Release asset or a DOI deposit) is a manual, approved step.

Retrieval verifies the archive hash, refuses unsafe paths, verifies every member
against the inventory, and only then extracts. The existing pinned-hash loaders
(N17-N20) still perform their own verification afterwards.
"""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

DEFAULT_ROOTS = ("outputs", "data/processed/m06")
INVENTORY_NAME = "EVIDENCE_INVENTORY.json"
ALLOWED_SUFFIXES = {".csv", ".json", ".parquet", ".txt", ".md", ".png", ".joblib", ".pkl", ".npz"}
LARGE_FILE_BYTES = 50 * 1024 * 1024
REVIEW_CHECKLIST = (
    "Contains only aggregate, publicly released NHS England A&E statistics and derived model outputs",
    "No patient-level, staff or personally identifiable data",
    "No credentials, tokens, .env files or local machine paths in JSON metadata",
    "Model files (.joblib/.pkl) are research artefacts; loading them executes pickled code - publish with that warning",
    "Licensing of NHS source data (Open Government Licence v3.0) acknowledged in the release notes",
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_inventory(repo: str | Path, roots=DEFAULT_ROOTS) -> dict:
    repo = Path(repo).resolve()
    files, warnings = [], []
    for root in roots:
        base = repo / root
        if not base.exists():
            warnings.append(f"Missing evidence root: {root}")
            continue
        for path in sorted(p for p in base.rglob("*") if p.is_file() or p.is_symlink()):
            rel = path.relative_to(repo).as_posix()
            if path.is_symlink():
                warnings.append(f"Symlink excluded: {rel}")
                continue
            size = path.stat().st_size
            if path.suffix.lower() not in ALLOWED_SUFFIXES:
                warnings.append(f"Unexpected file type (review before publishing): {rel}")
            if size > LARGE_FILE_BYTES:
                warnings.append(f"Large file (>50 MiB): {rel}")
            files.append({"path": rel, "bytes": size, "sha256": _file_sha256(path)})
    if not files:
        raise FileNotFoundError("No evidence files found under the requested roots")
    return {"schema_version": "1.0", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "roots": list(roots), "file_count": len(files), "total_bytes": sum(f["bytes"] for f in files),
            "files": files, "review_warnings": warnings, "review_checklist": list(REVIEW_CHECKLIST),
            "approved_for_publication": False}


def package_evidence(repo: str | Path, out_dir: str | Path, label: str, roots=DEFAULT_ROOTS) -> dict:
    """Write <label>.tar.gz, its inventory and SHA256SUMS. Never uploads."""
    repo = Path(repo).resolve()
    out = Path(out_dir).resolve()
    if out == repo or repo in out.parents and not str(out).startswith(str(repo / ".work")):
        raise ValueError("Write packages outside the repository or under .work/ to avoid committing them")
    out.mkdir(parents=True, exist_ok=True)
    inventory = build_inventory(repo, roots)
    inventory["label"] = label
    inv_bytes = (json.dumps(inventory, indent=2) + "\n").encode("utf-8")
    archive = out / f"{label}.tar.gz"
    with tarfile.open(archive, "w:gz", format=tarfile.PAX_FORMAT) as tar:
        info = tarfile.TarInfo(INVENTORY_NAME)
        info.size, info.mtime, info.mode = len(inv_bytes), 0, 0o644
        tar.addfile(info, io.BytesIO(inv_bytes))
        for entry in inventory["files"]:
            data = (repo / entry["path"]).read_bytes()
            info = tarfile.TarInfo(entry["path"])
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            tar.addfile(info, io.BytesIO(data))
    (out / INVENTORY_NAME).write_bytes(inv_bytes)
    archive_sha = _file_sha256(archive)
    (out / "SHA256SUMS").write_text(f"{archive_sha}  {archive.name}\n{_sha256(inv_bytes)}  {INVENTORY_NAME}\n",
                                    encoding="utf-8")
    return {"archive": str(archive), "archive_sha256": archive_sha, "inventory_sha256": _sha256(inv_bytes),
            "file_count": inventory["file_count"], "total_bytes": inventory["total_bytes"],
            "review_warnings": inventory["review_warnings"], "approved_for_publication": False}


def _safe_member(name: str) -> bool:
    p = PurePosixPath(name)
    return not (p.is_absolute() or ".." in p.parts or name.startswith("\\") or ":" in p.parts[0])


def verify_and_extract(archive: str | Path, expected_sha256: str, repo: str | Path,
                       allowed_roots=DEFAULT_ROOTS, dry_run: bool = False) -> dict:
    """Verify archive hash, member paths and member hashes before extracting anything."""
    archive, repo = Path(archive), Path(repo).resolve()
    actual = _file_sha256(archive)
    if actual != expected_sha256:
        raise ValueError(f"Archive SHA-256 mismatch: expected {expected_sha256}, got {actual}")
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        names = [m.name for m in members]
        if INVENTORY_NAME not in names:
            raise ValueError("Archive has no evidence inventory")
        inventory = json.loads(tar.extractfile(INVENTORY_NAME).read())
        expected = {f["path"]: f for f in inventory["files"]}
        payload = [m for m in members if m.name != INVENTORY_NAME]
        if {m.name for m in payload} != set(expected):
            raise ValueError("Archive members differ from the inventory")
        for m in payload:
            if not m.isfile() or not _safe_member(m.name):
                raise ValueError(f"Unsafe archive member: {m.name}")
            if not any(m.name == r or m.name.startswith(r.rstrip("/") + "/") for r in allowed_roots):
                raise ValueError(f"Archive member outside allowed evidence roots: {m.name}")
            data = tar.extractfile(m).read()
            if len(data) != expected[m.name]["bytes"] or _sha256(data) != expected[m.name]["sha256"]:
                raise ValueError(f"Member hash mismatch: {m.name}")
        written = []
        if not dry_run:
            for m in payload:
                target = (repo / m.name).resolve()
                if repo not in target.parents:
                    raise ValueError(f"Refusing to write outside the repository: {m.name}")
                if target.exists() and _file_sha256(target) != expected[m.name]["sha256"]:
                    raise ValueError(f"Existing file differs; refusing to overwrite: {m.name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tar.extractfile(m).read())
                written.append(m.name)
    return {"archive_sha256": actual, "verified_members": len(payload), "written": len(written),
            "dry_run": dry_run, "label": inventory.get("label")}
