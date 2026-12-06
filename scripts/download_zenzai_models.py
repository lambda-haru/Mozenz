#!/usr/bin/env python3
"""Download and verify Zenzai GGUF models from Hugging Face."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List

MODELS: Dict[str, Dict[str, object]] = {
    "small": {
        "repo": "Miwa-Keita/zenz-v3.2-small-gguf",
        "filename": "zenz-v3.2-small-Q5_K_M.gguf",
        "url": "https://huggingface.co/Miwa-Keita/zenz-v3.2-small-gguf/resolve/main/ggml-model-Q5_K_M.gguf?download=true",
        "sha256": "29c223d4c23327b80fd13ebb5ab2555057a46317997d5da391584ffbef0db673",
        "size": 73871936,
    },
    "xsmall": {
        "repo": "Miwa-Keita/zenz-v3.2-xsmall-gguf",
        "filename": "zenz-v3.2-xsmall-Q5_K_M.gguf",
        "url": "https://huggingface.co/Miwa-Keita/zenz-v3.2-xsmall-gguf/resolve/main/ggml-model-Q5_K_M.gguf?download=true",
        "sha256": "00c64b3d318045a708d0cad5434faccab10f5481a49e6362864551fd0995fa58",
        "size": 20970304,
    },
}

LICENSE_TEXT = """Zenzai Neural Kana-Kanji Conversion Models (zenz-v3.2)
=======================================================

Models included via scripts/download_zenzai_models.py:
- zenz-v3.2-small-Q5_K_M.gguf
  Source: https://huggingface.co/Miwa-Keita/zenz-v3.2-small-gguf
- zenz-v3.2-xsmall-Q5_K_M.gguf
  Source: https://huggingface.co/Miwa-Keita/zenz-v3.2-xsmall-gguf

Authors: Keita Miwa, Naoki Takahashi (azooKey / Zenzai)
License: Apache License, Version 2.0
https://www.apache.org/licenses/LICENSE-2.0
"""


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, expected_sha256: str, expected_size: int) -> None:
    tmp_path = dest.with_name(dest.name + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozenz-Model-Downloader/1.0"},
    )
    print(f"Downloading {dest.name} from {url} ...")
    with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:
        total = int(resp.headers.get("Content-Length", expected_size or 0))
        downloaded = 0
        last_pct = -1
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = int(downloaded * 100 / total)
                if pct // 10 != last_pct // 10:
                    last_pct = pct
                    print(f"  {dest.name}: {pct}% ({downloaded}/{total} bytes)", flush=True)

    actual_size = tmp_path.stat().st_size
    if expected_size and actual_size != expected_size:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Size mismatch for {dest.name}: expected {expected_size}, got {actual_size}"
        )

    actual_sha = compute_sha256(tmp_path)
    if actual_sha.lower() != expected_sha256.lower():
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA256 mismatch for {dest.name}: expected {expected_sha256}, got {actual_sha}"
        )

    os.replace(tmp_path, dest)
    print(f"Verified {dest.name} (sha256={actual_sha[:16]}...)")


def parse_args(argv: List[str]) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest",
        type=Path,
        default=repo_root / "models",
        help="Destination directory for downloaded GGUF files (default: models/)",
    )
    parser.add_argument(
        "--models",
        default="small,xsmall",
        help="Comma-separated list of model variants to download (default: small,xsmall)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if file already exists with valid SHA256",
    )
    return parser.parse_args(argv)


def main(argv: List[str]) -> int:
    args = parse_args(argv)
    dest_dir: Path = args.dest
    dest_dir.mkdir(parents=True, exist_ok=True)

    variants = [v.strip() for v in args.models.split(",") if v.strip()]
    if not variants:
        print("No models selected.", file=sys.stderr)
        return 1

    for variant in variants:
        if variant not in MODELS:
            print(
                f"Unknown model variant '{variant}'. Available: {', '.join(MODELS.keys())}",
                file=sys.stderr,
            )
            return 1

    for variant in variants:
        spec = MODELS[variant]
        target = dest_dir / str(spec["filename"])
        expected_sha = str(spec["sha256"])
        expected_size = int(spec["size"])

        if target.exists() and not args.force:
            if target.stat().st_size == expected_size and compute_sha256(target).lower() == expected_sha.lower():
                print(f"Already present and verified: {target}")
                continue
            print(f"Existing file {target.name} failed verification, re-downloading...")

        download_file(str(spec["url"]), target, expected_sha, expected_size)

    license_path = dest_dir / "ZENZAI_LICENSE.txt"
    license_path.write_text(LICENSE_TEXT, encoding="utf-8")
    print(f"Wrote license attribution: {license_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
