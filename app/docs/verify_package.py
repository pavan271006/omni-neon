"""Read-only standalone integrity verifier for Omni-Neon 6.0.0 Portable.
Run with: python_env\\Scripts\\python.exe -I -B app\\docs\\verify_package.py [fast|simple|research|full]
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent if (DOCS.parent / "omni_v6").is_dir() else DOCS.parent.parent


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_release_sha256(man: dict) -> str:
    payload = json.dumps(
        {
            "version": man["version"],
            "core_files": man["core_files"],
            "weights": man["weights"],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_full() -> int:
    index = DOCS / "PORTABLE_FILES.json"
    files = json.loads(index.read_text(encoding="utf-8"))
    if not files or "Omni.exe" not in files or "app/docs/RELEASE_MANIFEST.json" not in files:
        raise RuntimeError("Incomplete file list")
    total = 0
    for count, (name, digest) in enumerate(files.items(), 1):
        f = (ROOT / name).resolve(strict=False)
        if not f.is_relative_to(ROOT) or not f.is_file():
            raise RuntimeError(f"Missing file {name}")
        if _sha256(f) != digest:
            raise RuntimeError(f"File changed or damaged {name}")
        total += f.stat().st_size
        if count % 5000 == 0:
            print(f"Checked {count:,} of {len(files):,} files", flush=True)
    print(f"PASS full {len(files):,} files, {total:,} bytes, index SHA-256 {_sha256(index)}")
    return 0


def verify(mode: str = "simple") -> int:
    if mode == "full":
        return verify_full()
    if mode not in ("fast", "simple", "research", "commercial", "best"):
        raise SystemExit("Usage: python -I -B app/docs/verify_package.py [fast|simple|research|full]")
    man_path = DOCS / "RELEASE_MANIFEST.json"
    if not man_path.is_file():
        raise RuntimeError("Missing RELEASE_MANIFEST.json")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    if man.get("version") != "6.0.0":
        raise RuntimeError(f"Unexpected version: {man.get('version')}")
    expect_rel = compute_release_sha256(man)
    if man.get("release_sha256") != expect_rel:
        raise RuntimeError(
            f"Manifest release_sha256 mismatch: got {str(man.get('release_sha256'))[:16]} != expect {expect_rel[:16]}"
        )

    checked_files = 0
    for rel, expect in man["core_files"].items():
        p = (ROOT / rel).resolve(strict=False)
        if not p.is_relative_to(ROOT) or not p.is_file():
            raise RuntimeError(f"Missing or invalid core file: {rel}")
        got = _sha256(p)
        if got != expect:
            raise RuntimeError(f"SHA-256 mismatch for {rel}: got {got[:16]} != expect {expect[:16]}")
        checked_files += 1

    checked_weights = 0
    include_research = mode in ("research", "best")
    for rel, meta in man["weights"].items():
        if not include_research and not bool(meta.get("commercial_ok", False)):
            continue
        p = (ROOT / rel).resolve(strict=False)
        if not p.is_relative_to(ROOT) or not p.is_file():
            raise RuntimeError(f"Missing weight: {rel}")
        if p.stat().st_size != meta["bytes"]:
            raise RuntimeError(f"Size mismatch for {rel}")
        got = _sha256(p)
        if got != meta["sha256"]:
            raise RuntimeError(f"Weight SHA-256 mismatch for {rel}")
        checked_weights += 1

    print(f"PASS {mode} {checked_files} files {checked_weights} weights {man['release_sha256']}")
    return 0


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "simple"
    try:
        raise SystemExit(verify(arg))
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        raise SystemExit(f"Package check failed. {exc}") from None
