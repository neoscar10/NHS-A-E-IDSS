"""V1.4: record the exact Python environment that produced (or re-ran) research evidence.

    python scripts/record_environment.py --label original-windows-n17-n23

Writes environment/<label>.json (interpreter, platform, key package versions) and
environment/<label>-freeze.txt (full ``pip freeze``). Run it in the environment that
produced outputs/ so the original configuration is captured, not reconstructed.
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEY_PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "shap", "joblib", "threadpoolctl",
                "pyarrow", "matplotlib", "altair", "streamlit", "pytest", "nbformat", "nbclient")


def snapshot() -> dict:
    versions = {}
    for name in KEY_PACKAGES:
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            versions[name] = None
    return {"recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(), "implementation": platform.python_implementation(),
            "platform": platform.platform(), "machine": platform.machine(),
            "os_line_separator": repr(__import__("os").linesep), "packages": versions}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", required=True)
    parser.add_argument("--note", default="")
    args = parser.parse_args(argv)
    out = ROOT / "environment"
    out.mkdir(exist_ok=True)
    data = snapshot() | {"label": args.label, "note": args.note}
    (out / f"{args.label}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout
    (out / f"{args.label}-freeze.txt").write_text(freeze, encoding="utf-8")
    print(json.dumps(data, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
