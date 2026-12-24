"""Download official commercial-safe Omni-Neon weights from upstream Hugging Face repos.

Non-commercial research weights (TabPFN-3.5, Causilo 1.5) are NOT redistributed here;
pass --research for instructions on obtaining them directly from their authors.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SIMPLE_DIR = ROOT / "omni_v6" / "weights" / "simple"
RESEARCH_DIR = ROOT / "omni_v6" / "weights" / "research_only"


def _require_hf_hub():
    try:
        from huggingface_hub import hf_hub_download, snapshot_download
        return hf_hub_download, snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "Missing huggingface_hub. Install it first:\n"
            "  pip install huggingface_hub"
        ) from exc


def download_simple() -> None:
    hf_hub_download, snapshot_download = _require_hf_hub()
    SIMPLE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. all-MiniLM-L6-v2 (Apache-2.0) — offline text encoder
    minilm_dir = SIMPLE_DIR / "text_encoder" / "all-MiniLM-L6-v2"
    print("[1/4] Downloading all-MiniLM-L6-v2 (Apache-2.0)...")
    snapshot_download(
        repo_id="sentence-transformers/all-MiniLM-L6-v2",
        local_dir=str(minilm_dir),
        ignore_patterns=["*.bin", "*.onnx", "*.h5", "*.msgpack", "openvino/*"],
    )

    # 2. TabSil-1.5 (Apache-2.0)
    tabsil_dir = SIMPLE_DIR / "tabsil15"
    print("[2/4] Downloading TabSil-1.5 (Apache-2.0)...")
    tabsil_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("config.json", "model.safetensors"):
        hf_hub_download(
            repo_id="aiden-jeon/tabsil-1-5",
            filename=fname,
            local_dir=str(tabsil_dir),
        )

    # 3. TabICLv2 (Apache-2.0)
    print("[3/4] Downloading TabICLv2 checkpoints (Apache-2.0)...")
    for src_repo_file, dst_name in (
        ("tabicl-classifier-v2-20260212.ckpt", "tabicl_classification.ckpt"),
        ("tabicl-regressor-v2-20260212.ckpt", "tabicl_regression.ckpt"),
    ):
        try:
            got = hf_hub_download(repo_id="jingang/TabICL", filename=src_repo_file)
            shutil.copy2(got, SIMPLE_DIR / dst_name)
        except Exception as exc:
            print(f"  Note: could not fetch {src_repo_file} automatically ({exc}).")
            print(f"  Download manually from https://huggingface.co/jingang/TabICL -> {SIMPLE_DIR / dst_name}")

    # 4. Kumo-Medium & Kumo-Large (OpenMDW-1.1)
    print("[4/4] Downloading Kumo-Tabular checkpoints (OpenMDW-1.1)...")
    for fname in (
        "medium_classification.pt",
        "medium_regression.pt",
        "large_classification.pt",
        "large_regression.pt",
    ):
        try:
            hf_hub_download(
                repo_id="nvidia/Kumo-Tabular",
                filename=fname,
                local_dir=str(SIMPLE_DIR),
            )
        except Exception as exc:
            print(f"  Note: could not fetch {fname} automatically ({exc}).")
            print(f"  Download manually from https://huggingface.co/nvidia/Kumo-Tabular -> {SIMPLE_DIR / fname}")

    print("\nDone. Commercial-safe weights directory:", SIMPLE_DIR)


def show_research_instructions() -> None:
    RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    print(
        "\nResearch-only weights (NOT redistributed by this repository):\n"
        "  1. TabPFN-3.5 (tabpfn-3-5-license-v1.0, Non-Commercial)\n"
        "     Upstream: https://huggingface.co/Prior-Labs/tabpfn_3_5\n"
        f"     Place in: {RESEARCH_DIR / 'tabpfn35'}\n\n"
        "  2. Causilo 1.5 (Nums AI Non-Commercial License)\n"
        "     Obtain directly from Nums AI under their non-commercial license.\n"
        f"     Place in: {RESEARCH_DIR / 'causilo'} and {RESEARCH_DIR / 'causilo_cls'}\n\n"
        "Accept each upstream license directly before downloading.\n"
    )


def main() -> int:
    p = argparse.ArgumentParser(description="Download official Omni-Neon commercial-safe weights.")
    p.add_argument("--research", action="store_true", help="Show upstream instructions for non-commercial research weights.")
    args = p.parse_args()
    if args.research:
        show_research_instructions()
        return 0
    download_simple()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
