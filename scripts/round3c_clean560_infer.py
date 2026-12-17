"""Round 3-C Kaggle Cloud Kernel: Dual-process native-resolution TTA inference for DINOv2-Clean560 + DINOv2-518 + ConvNeXt-Base."""

import glob
import json
import os
import time
from typing import Dict, List, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist

from src.data.datasets_cloud import discover_input_mounts
from src.engine.infer_calibrate import (
    PALETTE_RGB,
    load_ckpt_model,
    postprocess_speckle_mask,
    predict_probs_tta_gpu,
)
from src.engine.train_ddp import cleanup_ddp, setup_ddp
from src.ops.fast_rle import rle_encode_multiclass_fast


def find_ckpts(input_root: str = "/kaggle/input") -> Dict[str, str]:
    ckpts: Dict[str, str] = {}
    for root, _, files in os.walk(input_root):
        for fn in sorted(files):
            if fn.startswith("best_") and fn.endswith(".pt"):
                ckpts[fn[len("best_"):-3]] = os.path.join(root, fn)
    return ckpts


def write_csv_native_probs(
    test_paths: List[str],
    probs_map: Dict[int, torch.Tensor],
    mult: Sequence[float],
    out_csv: str,
    min_area_b: int = 32,
    min_area_w: int = 64,
) -> Dict:
    m = np.asarray(mult, dtype=np.float32).reshape(4, 1, 1)
    rows = []
    cnts = np.zeros(4, dtype=np.int64)
    present = np.zeros(4, dtype=np.int64)
    shapes_seen = set()

    for idx, p in enumerate(test_paths):
        stem = os.path.splitext(os.path.basename(p))[0]
        pr = probs_map[idx].float().numpy()
        shapes_seen.add((int(pr.shape[1]), int(pr.shape[2])))
        cls_mask = (pr * m).argmax(axis=0).astype(np.uint8)
        if min_area_b > 0 or min_area_w > 0:
            cls_mask = postprocess_speckle_mask(cls_mask, min_area_b=min_area_b, min_area_w=min_area_w)
        bc = np.bincount(cls_mask.ravel(), minlength=4)[:4]
        cnts += bc
        present += (bc > 0).astype(np.int64)
        rles = rle_encode_multiclass_fast(cls_mask, order="C", num_classes=4)
        for c in range(4):
            rows.append({"id": f"{stem}_{c}", "class": c, "predicted": rles[c]})

    pd.DataFrame(rows).to_csv(out_csv, index=False)
    tot = max(1, int(cnts.sum()))
    return {
        "csv": os.path.basename(out_csv),
        "multipliers": [float(x) for x in mult],
        "min_area": [min_area_b, min_area_w],
        "native_shapes_seen": [list(s) for s in sorted(shapes_seen)],
        "pixel_fractions": [round(float(c) / tot, 6) for c in cnts.tolist()],
        "images_with_class": [int(x) for x in present.tolist()],
    }


def render_r3c_audit(
    test_paths: List[str],
    probs_map: Dict[int, torch.Tensor],
    val_dir: str,
    models_gpu0: Sequence[Tuple[torch.nn.Module, int, float]],
    clean560_only: Sequence[Tuple[torch.nn.Module, int, float]],
    out_png: str,
) -> None:
    target_names = [
        "12737.png", "12736.png", "12939_top_left.png", "0915.png",
        "10004.png", "10053.png", "10125.png", "1263.png", "0210.png",
    ]
    path_by_bn = {os.path.basename(p): (i, p) for i, p in enumerate(test_paths)}
    chosen: List[Tuple[str, np.ndarray, np.ndarray]] = []
    dev = torch.device("cuda:0")

    with torch.cuda.device(dev):
        for bn in target_names:
            if bn in path_by_bn:
                idx, p = path_by_bn[bn]
                rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
                pr_c560 = predict_probs_tta_gpu(clean560_only, rgb, device=dev, use_d4=True, scales=(1.0,)).cpu().numpy()
                chosen.append((p, pr_c560, probs_map[idx].float().numpy()))

        for vfn in ("0398.png", "0062.png"):
            vp = os.path.join(val_dir, vfn)
            if os.path.exists(vp):
                rgb = cv2.cvtColor(cv2.imread(vp), cv2.COLOR_BGR2RGB)
                pr_c560 = predict_probs_tta_gpu(clean560_only, rgb, device=dev, use_d4=True, scales=(1.0,)).cpu().numpy()
                pr_ens = predict_probs_tta_gpu(models_gpu0, rgb, device=dev, use_d4=True, scales=(1.0, 1.20)).cpu().numpy()
                chosen.append((vp, pr_c560, pr_ens))

    priors = [
        ("Natural [1, 0.72, 0.48, 1.00]", [1.0, 0.72, 0.48, 1.00], 24, 48),
        ("Bayes Bal [1, 0.48, 0.28, 1.18]", [1.0, 0.48, 0.28, 1.18], 36, 72),
        ("Bayes Strict [1, 0.30, 0.16, 1.28]", [1.0, 0.30, 0.16, 1.28], 48, 96),
    ]
    n_rows = max(1, len(chosen))
    fig, axes = plt.subplots(n_rows, 5, figsize=(18.5, 3.6 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    for r, (img_p, pr_c560, pr_ens) in enumerate(chosen):
        rgb = cv2.cvtColor(cv2.imread(img_p), cv2.COLOR_BGR2RGB)
        tag = "VAL" if "VAL" in img_p else "TEST"
        axes[r, 0].imshow(rgb)
        axes[r, 0].set_title(f"[{tag}] {os.path.basename(img_p)} ({rgb.shape[1]}x{rgb.shape[0]})", fontsize=8.5, fontweight="bold")
        axes[r, 0].axis("off")

        axes[r, 1].imshow(PALETTE_RGB[pr_c560.argmax(axis=0)])
        axes[r, 1].set_title("DINOv2-Clean560 (raw)", fontsize=8.5)
        axes[r, 1].axis("off")

        for c_idx, (title, mult, mb, mw) in enumerate(priors):
            m_arr = np.asarray(mult, dtype=np.float32).reshape(4, 1, 1)
            cls_m = postprocess_speckle_mask((pr_ens * m_arr).argmax(axis=0).astype(np.uint8), mb, mw)
            blend = (0.46 * rgb + 0.54 * PALETTE_RGB[cls_m]).astype(np.uint8)
            axes[r, 2 + c_idx].imshow(blend)
            axes[r, 2 + c_idx].set_title(title, fontsize=8.5)
            axes[r, 2 + c_idx].axis("off")

    plt.tight_layout()
    plt.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = "/kaggle/working"
    os.makedirs(out_dir, exist_ok=True)
    rank, local_rank, world_size = setup_ddp()
    device = torch.device(f"cuda:{local_rank}")

    mounts = discover_input_mounts("/kaggle/input")
    ckpts = find_ckpts("/kaggle/input")
    if rank == 0:
        print("FOUND CKPTS:", json.dumps(ckpts, indent=2), flush=True)

    m_clean560, _, _ = load_ckpt_model(ckpts["dinov2_clean560"], device)
    m_dino518, sz_d518, _ = load_ckpt_model(ckpts["dinov2_base_dpt"], device)
    m_conv512, sz_c512, _ = load_ckpt_model(ckpts["convnext_base"], device)

    # Include Swin-Base automatically if attached, otherwise 3-model Clean560-led blend
    if "swin_base" in ckpts:
        m_swin, sz_swin, _ = load_ckpt_model(ckpts["swin_base"], device)
        ens_models = [
            (m_clean560, 560, 0.46),
            (m_swin, sz_swin, 0.22),
            (m_dino518, sz_d518, 0.18),
            (m_conv512, sz_c512, 0.14),
        ]
    else:
        ens_models = [
            (m_clean560, 560, 0.58),
            (m_dino518, sz_d518, 0.24),
            (m_conv512, sz_c512, 0.18),
        ]

    test_paths = sorted(glob.glob(os.path.join(mounts["test_dir"], "*.png")))
    my_indices = list(range(rank, len(test_paths), world_size))
    my_dict: Dict[int, torch.Tensor] = {}

    t0 = time.perf_counter()
    with torch.cuda.device(device):
        for idx in my_indices:
            rgb = cv2.cvtColor(cv2.imread(test_paths[idx]), cv2.COLOR_BGR2RGB)
            pr = predict_probs_tta_gpu(ens_models, rgb, device=device, use_d4=True, scales=(1.0, 1.20))
            my_dict[idx] = pr.half().cpu()

    torch.save(my_dict, f"/tmp/r3c_probs_rank{rank}.pt")
    if world_size > 1:
        dist.barrier()

    if rank == 0:
        print(f"Dual-GPU native-shape TTA finished in {time.perf_counter()-t0:.1f}s!", flush=True)
        full_map: Dict[int, torch.Tensor] = {}
        for r_id in range(world_size):
            full_map.update(torch.load(f"/tmp/r3c_probs_rank{r_id}.pt", map_location="cpu"))

        render_r3c_audit(
            test_paths,
            full_map,
            mounts["val_dir"],
            ens_models,
            [(m_clean560, 560, 1.0)],
            os.path.join(out_dir, "visual_audit_r3c_clean560.png"),
        )

        # Also emit standalone Clean-560 natural calibration + 3 Bayes ensemble calibrations!
        subs = [
            write_csv_native_probs(test_paths, full_map, [1.0, 0.72, 0.48, 1.00], os.path.join(out_dir, "sub_r3c_clean_natural.csv"), 24, 48),
            write_csv_native_probs(test_paths, full_map, [1.0, 0.48, 0.28, 1.18], os.path.join(out_dir, "sub_r3c_bayes_balanced.csv"), 36, 72),
            write_csv_native_probs(test_paths, full_map, [1.0, 0.30, 0.16, 1.28], os.path.join(out_dir, "sub_r3c_bayes_strictrare.csv"), 48, 96),
            write_csv_native_probs(test_paths, full_map, [1.0, 0.60, 0.38, 0.72], os.path.join(out_dir, "sub_r3c_modtree_clean.csv"), 28, 56),
        ]
        with open(os.path.join(out_dir, "r3c_infer_report.json"), "w", encoding="utf-8") as f:
            json.dump({"ckpts": list(ckpts.keys()), "submissions": subs}, f, indent=2)
        print("R3C REPORT:", json.dumps(subs, indent=2), flush=True)

    cleanup_ddp(world_size)


if __name__ == "__main__":
    main()
