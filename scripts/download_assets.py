"""Download trained model checkpoints and contiguous training/validation dataset shards from GitHub Releases."""

import argparse
import os
import re
import subprocess
import sys
import urllib.request
from typing import Dict, List


TAG = "v1.0.0"


def _detect_repo() -> str:
    env_repo = os.environ.get("GC_GITHUB_REPO", "").strip()
    if env_repo:
        return env_repo
    try:
        raw = subprocess.check_output(
            ["git", "config", "--get", "remote.origin.url"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        m = re.search(r"github\.com[:/]([^/]+/[^/.]+?)(?:\.git)?$", raw)
        if m:
            return m.group(1)
    except Exception:
        pass
    raise RuntimeError("Pass --repo <owner/repo> or run inside a cloned GitHub repository.")

CHECKPOINT_FILES: List[str] = [
    "best_dinov2_clean560.pt",
    "best_dinov2_base_dpt.pt",
    "best_swin_clean512.pt",
    "best_swin_base.pt",
    "best_convnext_base.pt",
]

DATASET_FILES: Dict[str, str] = {
    "index.json": "index.json",
    "shard_0.bin": "shard_0.bin",
    "shard_1.bin": "shard_1.bin",
    "shard_2.bin": "shard_2.bin",
    "shard_3.bin": "shard_3.bin",
    "target_lab_stats.json": "target_lab_stats.json",
}


def _download(url: str, dest: str, force: bool = False) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "ground-cover-segmentation-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        expected = int(resp.headers.get("Content-Length", "0"))
        if not force and os.path.exists(dest) and expected > 0 and os.path.getsize(dest) == expected:
            print(f"[skip] {dest} ({expected / 1e6:.2f} MB already complete)")
            return
        tmp = dest + ".part"
        done = 0
        with open(tmp, "wb") as fh:
            while True:
                chunk = resp.read(4 * 1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if expected > 0:
                    pct = 100.0 * done / expected
                    sys.stdout.write(f"\r[down] {os.path.basename(dest)}: {done / 1e6:.1f}/{expected / 1e6:.1f} MB ({pct:.1f}%)")
                    sys.stdout.flush()
        sys.stdout.write("\n")
        if expected > 0 and done != expected:
            raise RuntimeError(f"Incomplete download for {dest}: got {done} bytes, expected {expected}")
        os.replace(tmp, dest)


def main() -> None:
    p = argparse.ArgumentParser(description="Download checkpoints and/or 38,061-tile binary shards from GitHub Release.")
    p.add_argument("--checkpoints", action="store_true", help="Download all 5 trained model checkpoints (~957 MB).")
    p.add_argument("--dataset", action="store_true", help="Download all 4 contiguous training/val shards + index (~4.39 GB).")
    p.add_argument("--all", action="store_true", help="Download both checkpoints and dataset shards.")
    p.add_argument("--repo", default="", help="GitHub owner/repo (auto-detected from git remote origin if omitted).")
    p.add_argument("--tag", default=TAG, help="Release tag to download from.")
    p.add_argument("--ckpt-dir", default="checkpoints", help="Destination directory for .pt weights.")
    p.add_argument("--shard-dir", default="gc_shards", help="Destination directory for contiguous dataset shards.")
    p.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = p.parse_args()

    if not (args.checkpoints or args.dataset or args.all):
        p.print_help()
        sys.exit(1)

    repo = args.repo.strip() or _detect_repo()
    base_url = f"https://github.com/{repo}/releases/download/{args.tag}"

    if args.checkpoints or args.all:
        for fn in CHECKPOINT_FILES:
            _download(f"{base_url}/{fn}", os.path.join(args.ckpt_dir, fn), force=args.force)

    if args.dataset or args.all:
        for asset_name, local_name in DATASET_FILES.items():
            _download(f"{base_url}/{asset_name}", os.path.join(args.shard_dir, local_name), force=args.force)


if __name__ == "__main__":
    main()
