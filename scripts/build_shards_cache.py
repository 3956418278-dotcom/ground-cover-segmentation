"""CPU Kaggle Cloud Kernel: Build reusable >37,000-tile PNG+JPEG contiguous binary shards (~2.25 GB) + raw-RGB purity audit."""

import json
import os
import shutil
import time
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.datasets_cloud import (
    compute_dhash64,
    compute_target_lab_stats,
    inspect_all_mounts,
    load_tile_from_record,
    prepare_contiguous_shards,
)


PALETTE_RGB = np.array([
    [190, 190, 190],  # 0: other
    [230,  40,  40],  # 1: buildings
    [ 35, 110, 235],  # 2: water
    [ 40, 185,  60],  # 3: trees
], dtype=np.uint8)


def save_pure_rgb_vs_mask_grid(train_recs: List[Dict], out_png: str) -> None:
    by_ds: Dict[str, List[Dict]] = {}
    for r in train_recs:
        if r.get("has_b") and r.get("has_t"):
            by_ds.setdefault(r["dataset"], []).append(r)
    for r in train_recs:
        if (r.get("has_b") or r.get("has_w")) and len(by_ds.get(r["dataset"], [])) < 2:
            by_ds.setdefault(r["dataset"], []).append(r)
    for r in train_recs:
        if len(by_ds.get(r["dataset"], [])) < 2:
            by_ds.setdefault(r["dataset"], []).append(r)

    rows_to_plot = []
    for ds in sorted(by_ds.keys()):
        for rec in by_ds[ds][:2]:
            rows_to_plot.append((ds, rec))

    n_rows = max(1, len(rows_to_plot))
    fig, axes = plt.subplots(n_rows, 3, figsize=(13.5, 4.1 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    fd_cache: Dict[str, int] = {}
    try:
        for row_idx, (ds, rec) in enumerate(rows_to_plot):
            img_rgb, m_c = load_tile_from_record(rec, fd_cache=fd_cache)
            vis_m = np.where(m_c[..., None] < 4, PALETTE_RGB[np.minimum(m_c, 3)], 0).astype(np.uint8)
            qa_blend = np.where(
                m_c[..., None] < 4,
                (0.58 * img_rgb + 0.42 * vis_m).astype(np.uint8),
                (0.35 * img_rgb).astype(np.uint8),
            )

            axes[row_idx, 0].imshow(img_rgb)
            axes[row_idx, 0].set_title(f"[{ds}] Pure Raw Input RGB (Actual Model Input)", fontsize=9.5, fontweight="bold")
            axes[row_idx, 0].axis("off")

            axes[row_idx, 1].imshow(vis_m)
            axes[row_idx, 1].set_title(
                f"[{ds}] Separate 4-Class Mask (B={rec['has_b']} W={rec['has_w']} T={rec['has_t']})",
                fontsize=9.5,
            )
            axes[row_idx, 1].axis("off")

            axes[row_idx, 2].imshow(qa_blend)
            axes[row_idx, 2].set_title(f"[{ds}] Human Alignment QA Overlay (Black=Ignore255)", fontsize=9.5)
            axes[row_idx, 2].axis("off")
    finally:
        for fd in fd_cache.values():
            try:
                os.close(fd)
            except OSError:
                pass

    plt.tight_layout()
    plt.savefig(out_png, dpi=145, bbox_inches="tight")
    plt.close(fig)


def run_antileakage_check_from_shards(train_recs: List[Dict], val_dir: str, test_dir: str) -> Dict:
    target_hashes = set()
    for d in (val_dir, test_dir):
        if not d or not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            if fn.endswith(".png"):
                im = cv2.imread(os.path.join(d, fn))
                if im is not None:
                    target_hashes.add(compute_dhash64(im))

    hits = 0
    step = max(1, len(train_recs) // 3000)
    checked = 0
    fd_cache: Dict[str, int] = {}
    try:
        for rec in train_recs[::step]:
            img_rgb, _ = load_tile_from_record(rec, fd_cache=fd_cache)
            h = compute_dhash64(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
            if h in target_hashes:
                hits += 1
            checked += 1
    finally:
        for fd in fd_cache.values():
            try:
                os.close(fd)
            except OSError:
                pass
    return {"target_hashes": len(target_hashes), "checked_train_tiles": checked, "exact_dhash_hits": hits}


def main() -> None:
    out_dir = "/kaggle/working"
    shard_dir = os.path.join(out_dir, "gc_shards")
    os.makedirs(shard_dir, exist_ok=True)

    schema_report = inspect_all_mounts("/kaggle/input")
    mounts = schema_report["mounts"]
    print("MOUNTS:", json.dumps(mounts, indent=2), flush=True)
    with open(os.path.join(out_dir, "recon_schema.json"), "w", encoding="utf-8") as f:
        json.dump(schema_report, f, indent=2)

    target_stats = compute_target_lab_stats(mounts["val_dir"], mounts["test_dir"])
    with open(os.path.join(out_dir, "target_lab_stats.json"), "w", encoding="utf-8") as f:
        json.dump(target_stats, f, indent=2)

    t0 = time.perf_counter()
    train_recs, val_recs, manifest_summary = prepare_contiguous_shards(
        mounts,
        shard_dir=shard_dir,
        val_ratio=0.065,
        seed=42,
        max_workers=4,
        target_lab_stats=target_stats,
        num_shards=4,
    )
    manifest_summary["shard_build_sec"] = round(time.perf_counter() - t0, 2)
    manifest_summary["free_working_gb_after"] = round(shutil.disk_usage(out_dir).free / (1024 ** 3), 2)
    print("SHARD BUILD SUMMARY:", json.dumps(manifest_summary, indent=2), flush=True)
    assert manifest_summary["n_unique_train"] >= 20000, (
        f"Expected >=20,000 unique train tiles, got {manifest_summary['n_unique_train']}"
    )

    save_pure_rgb_vs_mask_grid(train_recs, os.path.join(out_dir, "recon_pure_rgb_vs_mask.png"))
    leak_stats = run_antileakage_check_from_shards(train_recs, mounts["val_dir"], mounts["test_dir"])
    print("ANTI-LEAKAGE:", json.dumps(leak_stats), flush=True)

    with open(os.path.join(out_dir, "shard_cache_report.json"), "w", encoding="utf-8") as f:
        json.dump({
            "manifest_summary": manifest_summary,
            "anti_leakage": leak_stats,
        }, f, indent=2)
    print("[DONE] Reusable 4-shard dataset cache published in /kaggle/working/gc_shards.", flush=True)


if __name__ == "__main__":
    main()
