"""Round 4-A Kaggle Cloud Kernel: 4-Family (DINOv2-Clean560 + Swin-Base + DINOv2-518 + ConvNeXt-Base) 1:1 Tiled Inference & Rare-Consensus Gate."""

import glob
import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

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
    predict_probs_tiled_1to1_gpu,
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


def decode_calibrated_mask(
    pr: np.ndarray,
    mult: Sequence[float],
    min_area_b: int = 20,
    min_area_w: int = 44,
    rare_min_support: Optional[np.ndarray] = None,
    water_gate: float = 0.0,
    bldg_gate: float = 0.0,
) -> np.ndarray:
    adj = pr * np.asarray(mult, dtype=np.float32).reshape(4, 1, 1)
    if rare_min_support is not None:
        # Suppress single-family shadow-water or boulder-building hallucinations when cross-family minimum prob is tiny
        if bldg_gate > 0.0:
            adj[1] = np.where(rare_min_support[0] >= bldg_gate, adj[1], 0.0)
        if water_gate > 0.0:
            adj[2] = np.where(rare_min_support[1] >= water_gate, adj[2], 0.0)
    cls_mask = adj.argmax(axis=0).astype(np.uint8)
    if min_area_b > 0 or min_area_w > 0:
        # Scale min_area proportionally on 1005x1005 4x-area tiles so tiny speckles on large tiles are filtered consistently
        area_scale = max(1.0, (pr.shape[1] * pr.shape[2]) / (512.0 * 512.0))
        mb = int(round(min_area_b * area_scale))
        mw = int(round(min_area_w * area_scale))
        cls_mask = postprocess_speckle_mask(cls_mask, min_area_b=mb, min_area_w=mw)
    return cls_mask


def write_csv_r4a(
    test_paths: List[str],
    probs_map: Dict[int, torch.Tensor],
    support_map: Dict[int, torch.Tensor],
    mult: Sequence[float],
    out_csv: str,
    min_area_b: int = 20,
    min_area_w: int = 44,
    water_gate: float = 0.0,
    bldg_gate: float = 0.0,
) -> Dict:
    rows = []
    cnts = np.zeros(4, dtype=np.int64)
    present = np.zeros(4, dtype=np.int64)
    large_tile_cnt = 0

    for idx, p in enumerate(test_paths):
        stem = os.path.splitext(os.path.basename(p))[0]
        pr = probs_map[idx].float().numpy()
        if max(pr.shape[1], pr.shape[2]) >= 720:
            large_tile_cnt += 1
        sup = support_map[idx].float().numpy() if (water_gate > 0.0 or bldg_gate > 0.0) else None
        cls_mask = decode_calibrated_mask(
            pr,
            mult,
            min_area_b=min_area_b,
            min_area_w=min_area_w,
            rare_min_support=sup,
            water_gate=water_gate,
            bldg_gate=bldg_gate,
        )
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
        "min_area_base512": [min_area_b, min_area_w],
        "water_gate": water_gate,
        "bldg_gate": bldg_gate,
        "n_large_1to1_tiled_images": large_tile_cnt,
        "pixel_fractions": [round(float(c) / tot, 6) for c in cnts.tolist()],
        "images_with_class": [int(x) for x in present.tolist()],
    }


def render_r4a_tiled_audit(
    test_paths: List[str],
    probs_map: Dict[int, torch.Tensor],
    support_map: Dict[int, torch.Tensor],
    ens_models: Sequence[Tuple[torch.nn.Module, int, float]],
    out_png: str,
) -> None:
    """Visual comparison highlighting 1005x1005 large mosaics (Non-Tiled vs 1:1 Tiled) + shadow-water gate."""
    # Find 4 large >=720px test images with buildings/water + 4 key diagnostic 500x500 scenes
    large_candidates = []
    for idx, p in enumerate(test_paths):
        pr = probs_map[idx]
        if max(pr.shape[1], pr.shape[2]) >= 720:
            rare_score = float(pr[1].mean() * 2.0 + pr[2].mean() * 2.5 + pr[3].mean() * 0.05)
            large_candidates.append((rare_score, idx, p))
    large_candidates.sort(reverse=True)
    chosen_idxs = [idx for _, idx, _ in large_candidates[:5]]

    key_names = ["10004.png", "10053.png", "0915.png", "10125.png", "1263.png"]
    by_bn = {os.path.basename(p): i for i, p in enumerate(test_paths)}
    for kn in key_names:
        if kn in by_bn and by_bn[kn] not in chosen_idxs:
            chosen_idxs.append(by_bn[kn])

    dev = torch.device("cuda:0")
    n_rows = len(chosen_idxs)
    fig, axes = plt.subplots(n_rows, 4, figsize=(16.0, 3.8 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    with torch.cuda.device(dev):
        for r, idx in enumerate(chosen_idxs):
            p = test_paths[idx]
            rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            pr_tiled = probs_map[idx].float().numpy()
            sup = support_map[idx].float().numpy()
            pr_untiled = predict_probs_tta_gpu(ens_models, rgb, device=dev, use_d4=True, scales=(1.0,)).cpu().numpy()

            axes[r, 0].imshow(rgb)
            axes[r, 0].set_title(f"{os.path.basename(p)} ({rgb.shape[1]}x{rgb.shape[0]})", fontsize=8.5, fontweight="bold")
            axes[r, 0].axis("off")

            m_unt = decode_calibrated_mask(pr_untiled, [1.0, 0.62, 0.42, 0.56], 20, 44)
            axes[r, 1].imshow((0.46 * rgb + 0.54 * PALETTE_RGB[m_unt]).astype(np.uint8))
            axes[r, 1].set_title("4-Family Global-Resize Only", fontsize=8.5)
            axes[r, 1].axis("off")

            m_til = decode_calibrated_mask(pr_tiled, [1.0, 0.62, 0.42, 0.56], 20, 44)
            axes[r, 2].imshow((0.46 * rgb + 0.54 * PALETTE_RGB[m_til]).astype(np.uint8))
            axes[r, 2].set_title("4-Family + 1:1 Sliding-Window Tiled", fontsize=8.5)
            axes[r, 2].axis("off")

            m_con = decode_calibrated_mask(pr_tiled, [1.0, 0.65, 0.44, 0.52], 20, 44, sup, water_gate=0.14, bldg_gate=0.12)
            axes[r, 3].imshow((0.46 * rgb + 0.54 * PALETTE_RGB[m_con]).astype(np.uint8))
            axes[r, 3].set_title("1:1 Tiled + Cross-Family Shadow Gate", fontsize=8.5)
            axes[r, 3].axis("off")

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
        print("R4A CKPTS:", json.dumps(ckpts, indent=2), flush=True)

    m_clean560, _, _ = load_ckpt_model(ckpts["dinov2_clean560"], device)
    m_swin, sz_swin, _ = load_ckpt_model(ckpts["swin_base"], device)
    m_dino518, sz_d518, _ = load_ckpt_model(ckpts["dinov2_base_dpt"], device)
    m_conv512, sz_c512, _ = load_ckpt_model(ckpts["convnext_base"], device)

    # Full 4-Checkpoint 3-Family Ensemble combining Private-LB king Swin-Base + Public/Clean king DINOv2-Clean560
    dino_pair = [(m_clean560, 560, 0.68), (m_dino518, sz_d518, 0.32)]
    swin_conv_pair = [(m_swin, sz_swin, 0.67), (m_conv512, sz_c512, 0.33)]
    ens_models = [
        (m_clean560, 560, 0.38),
        (m_swin, sz_swin, 0.28),
        (m_dino518, sz_d518, 0.19),
        (m_conv512, sz_c512, 0.15),
    ]

    test_paths = sorted(glob.glob(os.path.join(mounts["test_dir"], "*.png")))
    my_indices = list(range(rank, len(test_paths), world_size))
    my_probs: Dict[int, torch.Tensor] = {}
    my_support: Dict[int, torch.Tensor] = {}

    t0 = time.perf_counter()
    with torch.cuda.device(device):
        for idx in my_indices:
            rgb = cv2.cvtColor(cv2.imread(test_paths[idx]), cv2.COLOR_BGR2RGB)
            # Compute DINO-family vs Swin/ConvNeXt-family 1:1 tiled predictions so we get BOTH weighted ensemble AND cross-family min-support!
            p_dino = predict_probs_tiled_1to1_gpu(dino_pair, rgb, device=device, use_d4=True, small_scales=(1.0, 1.22))
            p_swco = predict_probs_tiled_1to1_gpu(swin_conv_pair, rgb, device=device, use_d4=True, small_scales=(1.0, 1.22))
            p_ens = 0.57 * p_dino + 0.43 * p_swco
            min_sup = torch.minimum(p_dino[1:3], p_swco[1:3])  # (2, H, W): cross-family min prob for [buildings, water]
            my_probs[idx] = p_ens.half().cpu()
            my_support[idx] = min_sup.half().cpu()

    torch.save({"probs": my_probs, "support": my_support}, f"/tmp/r4a_rank{rank}.pt")
    if world_size > 1:
        dist.barrier()

    if rank == 0:
        print(f"R4A 4-Family 1:1 Tiled inference completed in {time.perf_counter()-t0:.1f}s!", flush=True)
        full_probs: Dict[int, torch.Tensor] = {}
        full_sup: Dict[int, torch.Tensor] = {}
        for r_id in range(world_size):
            part = torch.load(f"/tmp/r4a_rank{r_id}.pt", map_location="cpu")
            full_probs.update(part["probs"])
            full_sup.update(part["support"])

        render_r4a_tiled_audit(
            test_paths,
            full_probs,
            full_sup,
            ens_models,
            os.path.join(out_dir, "visual_audit_r4a_tiled_4family.png"),
        )

        subs = [
            write_csv_r4a(test_paths, full_probs, full_sup, [1.0, 0.62, 0.42, 0.62], os.path.join(out_dir, "sub_r4a_tiled_m62.csv"), 20, 44, 0.0, 0.0),
            write_csv_r4a(test_paths, full_probs, full_sup, [1.0, 0.64, 0.44, 0.50], os.path.join(out_dir, "sub_r4a_tiled_m50.csv"), 20, 44, 0.0, 0.0),
            write_csv_r4a(test_paths, full_probs, full_sup, [1.0, 0.66, 0.44, 0.40], os.path.join(out_dir, "sub_r4a_tiled_m40.csv"), 20, 44, 0.0, 0.0),
            write_csv_r4a(test_paths, full_probs, full_sup, [1.0, 0.65, 0.44, 0.52], os.path.join(out_dir, "sub_r4a_tiled_consensus.csv"), 20, 44, water_gate=0.14, bldg_gate=0.12),
        ]
        with open(os.path.join(out_dir, "r4a_tiled_report.json"), "w", encoding="utf-8") as f:
            json.dump({"ckpts": list(ckpts.keys()), "submissions": subs}, f, indent=2)
        print("R4A REPORT:", json.dumps(subs, indent=2), flush=True)

    cleanup_ddp(world_size)


if __name__ == "__main__":
    main()
