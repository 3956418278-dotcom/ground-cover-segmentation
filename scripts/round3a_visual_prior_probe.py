"""Round 3-A Kaggle Cloud Kernel: Dual-T4 48-view ConvNeXt+DINOv2 target probability sweep & visual prior audit."""

from concurrent.futures import ThreadPoolExecutor
import glob
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data.datasets_cloud import discover_input_mounts
from src.engine.infer_calibrate import (
    PALETTE_RGB,
    load_ckpt_model,
    postprocess_speckle_mask,
    predict_probs_tta_gpu,
)
from src.ops.fast_rle import rle_encode_multiclass_fast


def find_ckpts(input_root: str = "/kaggle/input") -> Dict[str, str]:
    ckpts: Dict[str, str] = {}
    for root, _, files in os.walk(input_root):
        for fn in sorted(files):
            if fn.startswith("best_") and fn.endswith(".pt"):
                ckpts[fn[len("best_"):-3]] = os.path.join(root, fn)
    return ckpts


def load_models_on_device(
    ckpts: Dict[str, str],
    weights: Dict[str, float],
    device: torch.device,
) -> List[Tuple[torch.nn.Module, int, float, str]]:
    out = []
    for arch, path in sorted(ckpts.items()):
        mdl, sz, _ = load_ckpt_model(path, device)
        out.append((mdl, sz, weights.get(arch, 1.0), arch))
    return out


def compute_probs_parallel(
    img_paths: List[str],
    ckpts: Dict[str, str],
    weights: Dict[str, float],
    scales: Tuple[float, ...] = (0.875, 1.0, 1.25),
) -> List[np.ndarray]:
    """Compute float16 (4, H, W) 48-view TTA probability maps across all available GPUs in parallel."""
    ngpu = max(1, torch.cuda.device_count())
    per_gpu_models = []
    for g in range(ngpu):
        dev = torch.device(f"cuda:{g}")
        mdls = load_models_on_device(ckpts, weights, dev)
        per_gpu_models.append((dev, [(m, s, w) for (m, s, w, _) in mdls]))

    results: List[Optional[np.ndarray]] = [None] * len(img_paths)

    def _worker(gpu_idx: int, indices: List[int]) -> None:
        dev, mdls = per_gpu_models[gpu_idx]
        with torch.cuda.device(dev):
            for i in indices:
                bgr = cv2.imread(img_paths[i])
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                pr = predict_probs_tta_gpu(mdls, rgb, device=dev, use_d4=True, scales=scales)
                results[i] = pr.half().cpu().numpy()

    shards = [list(range(g, len(img_paths), ngpu)) for g in range(ngpu)]
    with ThreadPoolExecutor(max_workers=ngpu) as ex:
        futs = [ex.submit(_worker, g, shards[g]) for g in range(ngpu)]
        for ft in futs:
            ft.result()

    return [r for r in results if r is not None]


def eval_prior_fractions(probs_list: List[np.ndarray], mult: Sequence[float]) -> Dict:
    m = np.asarray(mult, dtype=np.float32).reshape(4, 1, 1)
    cnts = np.zeros(4, dtype=np.int64)
    present = np.zeros(4, dtype=np.int64)
    for pr in probs_list:
        cls_m = (pr.astype(np.float32) * m).argmax(axis=0)
        bc = np.bincount(cls_m.ravel(), minlength=4)[:4]
        cnts += bc
        present += (bc > 25).astype(np.int64)
    tot = max(1, int(cnts.sum()))
    return {
        "multipliers": [float(x) for x in mult],
        "pixel_fractions": [round(float(c) / tot, 6) for c in cnts.tolist()],
        "images_present_gt25px": [int(x) for x in present.tolist()],
    }


def write_csv_from_cached_probs(
    test_paths: List[str],
    test_probs: List[np.ndarray],
    mult: Sequence[float],
    out_csv: str,
    rle_order: str = "C",
    min_area_b: int = 16,
    min_area_w: int = 24,
) -> Dict:
    m = np.asarray(mult, dtype=np.float32).reshape(4, 1, 1)
    rows = []
    cnts = np.zeros(4, dtype=np.int64)
    present = np.zeros(4, dtype=np.int64)
    for p, pr in zip(test_paths, test_probs):
        stem = os.path.splitext(os.path.basename(p))[0]
        cls_mask = (pr.astype(np.float32) * m).argmax(axis=0).astype(np.uint8)
        if min_area_b > 0 or min_area_w > 0:
            cls_mask = postprocess_speckle_mask(cls_mask, min_area_b=min_area_b, min_area_w=min_area_w)
        bc = np.bincount(cls_mask.ravel(), minlength=4)[:4]
        cnts += bc
        present += (bc > 0).astype(np.int64)
        rles = rle_encode_multiclass_fast(cls_mask, order=rle_order, num_classes=4)
        for c in range(4):
            rows.append({"id": f"{stem}_{c}", "class": c, "predicted": rles[c]})
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    tot = max(1, int(cnts.sum()))
    return {
        "csv": os.path.basename(out_csv),
        "multipliers": [float(x) for x in mult],
        "min_area": [min_area_b, min_area_w],
        "pixel_fractions": [round(float(c) / tot, 6) for c in cnts.tolist()],
        "images_with_class": [int(x) for x in present.tolist()],
    }


def render_multi_prior_visual_audit(
    sample_items: List[Tuple[str, np.ndarray]],
    ckpts: Dict[str, str],
    out_png: str,
) -> None:
    """Render 6-column target visual diagnostic across rare building, water, and bush/tree scenes."""
    dev = torch.device("cuda:0")
    indiv = {}
    for arch, p in sorted(ckpts.items()):
        mdl, sz, _ = load_ckpt_model(p, dev)
        indiv[arch] = (mdl, sz)

    priors_to_show = [
        ("Raw [1,1,1,1]", [1.0, 1.0, 1.0, 1.0]),
        ("Prior A [1, 0.7, 0.55, 0.22]", [1.0, 0.70, 0.55, 0.22]),
        ("Prior B [1, 0.65, 0.50, 0.13]", [1.0, 0.65, 0.50, 0.13]),
        ("Prior C [1, 0.60, 0.45, 0.08]", [1.0, 0.60, 0.45, 0.08]),
    ]
    n_rows = len(sample_items)
    n_cols = 1 + len(indiv) + len(priors_to_show)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.5 * n_cols, 3.4 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    for r, (img_p, ens_pr) in enumerate(sample_items):
        rgb = cv2.cvtColor(cv2.imread(img_p), cv2.COLOR_BGR2RGB)
        tag = "VAL" if "VAL" in img_p else "TEST"
        axes[r, 0].imshow(rgb)
        axes[r, 0].set_title(f"[{tag}] {os.path.basename(img_p)}", fontsize=8, fontweight="bold")
        axes[r, 0].axis("off")

        col = 1
        for arch, (mdl, sz) in sorted(indiv.items()):
            pr_single = predict_probs_tta_gpu([(mdl, sz, 1.0)], rgb, device=dev, use_d4=True, scales=(1.0,)).cpu().numpy()
            vis_s = PALETTE_RGB[pr_single.argmax(axis=0)]
            axes[r, col].imshow(vis_s)
            axes[r, col].set_title(f"{arch} (raw)", fontsize=8)
            axes[r, col].axis("off")
            col += 1

        for title, mult in priors_to_show:
            m_arr = np.asarray(mult, dtype=np.float32).reshape(4, 1, 1)
            cls_m = postprocess_speckle_mask((ens_pr.astype(np.float32) * m_arr).argmax(axis=0).astype(np.uint8), 16, 24)
            blend = (0.48 * rgb + 0.52 * PALETTE_RGB[cls_m]).astype(np.uint8)
            axes[r, col].imshow(blend)
            axes[r, col].set_title(title, fontsize=8)
            axes[r, col].axis("off")
            col += 1

    plt.tight_layout()
    plt.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = "/kaggle/working"
    os.makedirs(out_dir, exist_ok=True)

    mounts = discover_input_mounts("/kaggle/input")
    ckpts = find_ckpts("/kaggle/input")
    print("FOUND CKPTS:", json.dumps(ckpts, indent=2), flush=True)
    assert len(ckpts) >= 2, f"Expected >=2 checkpoints, got {ckpts}"

    # Favor higher-scoring DINOv2-Reg4-DPT (0.58) + ConvNeXt-Base (0.42)
    weights = {"dinov2_base_dpt": 0.58, "convnext_base": 0.42}

    val_paths = sorted(glob.glob(os.path.join(mounts["val_dir"], "*.png")))
    test_paths = sorted(glob.glob(os.path.join(mounts["test_dir"], "*.png")))

    print(f"Computing 48-view MS+8-D4 TTA probs on {len(val_paths)} VAL and {len(test_paths)} TEST images across {torch.cuda.device_count()} GPUs...", flush=True)
    val_probs = compute_probs_parallel(val_paths, ckpts, weights, scales=(0.875, 1.0, 1.25))
    test_probs = compute_probs_parallel(test_paths, ckpts, weights, scales=(0.875, 1.0, 1.25))

    # Sweep tree, water, and building multipliers on both VAL and TEST to measure exact target pixel curves
    tree_sweep = []
    for mt in (1.0, 0.60, 0.40, 0.28, 0.22, 0.16, 0.13, 0.10, 0.08, 0.06):
        tree_sweep.append({
            "m_tree": mt,
            "val": eval_prior_fractions(val_probs, [1.0, 0.70, 0.55, mt])["pixel_fractions"],
            "test": eval_prior_fractions(test_probs, [1.0, 0.70, 0.55, mt])["pixel_fractions"],
        })

    rare_sweep = []
    for mb in (1.0, 0.80, 0.65, 0.50, 0.35):
        for mw in (1.0, 0.75, 0.55, 0.40, 0.28):
            rare_sweep.append({
                "m_b": mb,
                "m_w": mw,
                "test_frac": eval_prior_fractions(test_probs, [1.0, mb, mw, 0.16])["pixel_fractions"],
                "test_imgs": eval_prior_fractions(test_probs, [1.0, mb, mw, 0.16])["images_present_gt25px"],
            })

    # Pick 12 diverse VAL + TEST scenes (4 high-building, 4 high-water, 4 mixed tree/scrub) for human/agent visual audit
    all_items = list(zip(val_paths, val_probs)) + list(zip(test_paths[:200], test_probs[:200]))
    by_bldg = sorted(all_items, key=lambda x: float(x[1][1].mean()), reverse=True)[:4]
    used = {x[0] for x in by_bldg}
    by_water = [x for x in sorted(all_items, key=lambda x: float(x[1][2].mean()), reverse=True) if x[0] not in used][:4]
    used.update(x[0] for x in by_water)
    by_trees = [x for x in sorted(all_items, key=lambda x: float((x[1][3] > 0.35).mean() - (x[1][3] > 0.80).mean()), reverse=True) if x[0] not in used][:4]
    selected_12 = by_bldg + by_water + by_trees

    render_multi_prior_visual_audit(selected_12, ckpts, os.path.join(out_dir, "visual_audit_trees_water_bldg.png"))

    # Emit 3 distinct calibrated 48-view 2-Family submissions spanning the physical prior curve
    subs_meta = [
        write_csv_from_cached_probs(test_paths, test_probs, [1.0, 0.80, 0.45, 0.35], os.path.join(out_dir, "sub_r3a_ens_conservative.csv")),
        write_csv_from_cached_probs(test_paths, test_probs, [1.0, 0.70, 0.55, 0.18], os.path.join(out_dir, "sub_r3a_ens_midprior.csv")),
        write_csv_from_cached_probs(test_paths, test_probs, [1.0, 0.65, 0.50, 0.11], os.path.join(out_dir, "sub_r3a_ens_tighttree.csv")),
    ]

    report = {
        "weights": weights,
        "tree_sweep": tree_sweep,
        "rare_sweep": rare_sweep,
        "submissions": subs_meta,
    }
    with open(os.path.join(out_dir, "r3a_prior_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("R3A PRIOR REPORT:", json.dumps({"tree_sweep": tree_sweep, "submissions": subs_meta}, indent=2), flush=True)


if __name__ == "__main__":
    main()
