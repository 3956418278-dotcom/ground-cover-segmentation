"""Round 4-C Kaggle Cloud Kernel: 74%-Clean-Specialist 5-Ckpt 1:1-Tiled Peak Calibration Sprint (unbiased rare recall + shadow gate + tight tree prior)."""

import glob
import json
import os
import time
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist

from src.data.datasets_cloud import discover_input_mounts
from src.engine.infer_calibrate import (
    load_ckpt_model,
    postprocess_speckle_mask,
    predict_probs_tiled_1to1_gpu,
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


def write_csv_peak(
    test_paths: List[str],
    probs_map: Dict[int, torch.Tensor],
    sup_map: Dict[int, torch.Tensor],
    mult: Sequence[float],
    out_csv: str,
    min_area_b: int = 8,
    min_area_w: int = 14,
    water_gate: float = 0.11,
    bldg_gate: float = 0.08,
) -> Dict:
    rows = []
    cnts = np.zeros(4, dtype=np.int64)
    present = np.zeros(4, dtype=np.int64)
    m_arr = np.asarray(mult, dtype=np.float32).reshape(4, 1, 1)

    for idx, p in enumerate(test_paths):
        stem = os.path.splitext(os.path.basename(p))[0]
        pr = probs_map[idx].float().numpy()
        adj = pr * m_arr
        if water_gate > 0.0 or bldg_gate > 0.0:
            sup = sup_map[idx].float().numpy()
            if bldg_gate > 0.0:
                adj[1] = np.where(sup[0] >= bldg_gate, adj[1], 0.0)
            if water_gate > 0.0:
                adj[2] = np.where(sup[1] >= water_gate, adj[2], 0.0)
        cls_mask = adj.argmax(axis=0).astype(np.uint8)
        if min_area_b > 0 or min_area_w > 0:
            area_scale = max(1.0, (pr.shape[1] * pr.shape[2]) / (512.0 * 512.0))
            cls_mask = postprocess_speckle_mask(
                cls_mask,
                min_area_b=int(round(min_area_b * area_scale)),
                min_area_w=int(round(min_area_w * area_scale)),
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
        "pixel_fractions": [round(float(c) / tot, 6) for c in cnts.tolist()],
        "images_with_class": [int(x) for x in present.tolist()],
    }


def main() -> None:
    out_dir = "/kaggle/working"
    os.makedirs(out_dir, exist_ok=True)
    rank, local_rank, world_size = setup_ddp()
    device = torch.device(f"cuda:{local_rank}")

    mounts = discover_input_mounts("/kaggle/input")
    ckpts = find_ckpts("/kaggle/input")
    if rank == 0:
        print("R4C CKPTS:", json.dumps(ckpts, indent=2), flush=True)

    m_dino_c, _, _ = load_ckpt_model(ckpts["dinov2_clean560"], device)
    m_swin_c, _, _ = load_ckpt_model(ckpts["swin_clean512"], device)
    m_dino_b, sz_db, _ = load_ckpt_model(ckpts["dinov2_base_dpt"], device)
    m_swin_b, sz_sb, _ = load_ckpt_model(ckpts["swin_base"], device)
    m_conv_b, sz_cb, _ = load_ckpt_model(ckpts["convnext_base"], device)

    # 74% total weight on LoveDA-free Clean-20.5k DACS Specialists (0.44 DINOv2-Clean560 + 0.30 Swin-Clean512)
    # + 26% on broad 35.9k Teachers (0.12 DINOv2-518 + 0.08 Swin-Base + 0.06 ConvNeXt-Base)
    dino_grp = [(m_dino_c, 560, 0.786), (m_dino_b, sz_db, 0.214)]        # 0.56 total
    swin_conv_grp = [(m_swin_c, 512, 0.682), (m_swin_b, sz_sb, 0.182), (m_conv_b, sz_cb, 0.136)]  # 0.44 total

    test_paths = sorted(glob.glob(os.path.join(mounts["test_dir"], "*.png")))
    my_indices = list(range(rank, len(test_paths), world_size))
    my_probs: Dict[int, torch.Tensor] = {}
    my_sup: Dict[int, torch.Tensor] = {}

    t0 = time.perf_counter()
    with torch.cuda.device(device):
        for idx in my_indices:
            rgb = cv2.cvtColor(cv2.imread(test_paths[idx]), cv2.COLOR_BGR2RGB)
            p_dino = predict_probs_tiled_1to1_gpu(dino_grp, rgb, device=device, use_d4=True, small_scales=(1.0, 1.22))
            p_swco = predict_probs_tiled_1to1_gpu(swin_conv_grp, rgb, device=device, use_d4=True, small_scales=(1.0, 1.22))
            p_ens = 0.56 * p_dino + 0.44 * p_swco
            my_probs[idx] = p_ens.half().cpu()
            my_sup[idx] = torch.minimum(p_dino[1:3], p_swco[1:3]).half().cpu()

    torch.save({"probs": my_probs, "sup": my_sup}, f"/tmp/r4c_rank{rank}.pt")
    if world_size > 1:
        dist.barrier()

    if rank == 0:
        print(f"R4C 74%-Clean-Specialist 5-Ckpt inference completed in {time.perf_counter()-t0:.1f}s!", flush=True)
        full_p: Dict[int, torch.Tensor] = {}
        full_s: Dict[int, torch.Tensor] = {}
        for r_id in range(world_size):
            part = torch.load(f"/tmp/r4c_rank{r_id}.pt", map_location="cpu")
            full_p.update(part["probs"])
            full_s.update(part["sup"])

        # Explore the exact positive gradient discovered in R4A:
        # Restore unbiased building/water shoreline recall (protected by cross-family shadow gate!) + tighten tree halo m_tree in {0.32, 0.25, 0.19}
        subs = [
            write_csv_peak(test_paths, full_p, full_s, [1.0, 0.92, 0.78, 0.34], os.path.join(out_dir, "sub_r4c_peak_t34_rarerec.csv"), 8, 14, water_gate=0.11, bldg_gate=0.08),
            write_csv_peak(test_paths, full_p, full_s, [1.0, 1.05, 0.88, 0.26], os.path.join(out_dir, "sub_r4c_peak_t26_rarerec.csv"), 8, 14, water_gate=0.12, bldg_gate=0.09),
            write_csv_peak(test_paths, full_p, full_s, [1.0, 0.78, 0.56, 0.30], os.path.join(out_dir, "sub_r4c_peak_t30_balanced.csv"), 12, 22, water_gate=0.11, bldg_gate=0.08),
            write_csv_peak(test_paths, full_p, full_s, [1.0, 0.72, 0.52, 0.20], os.path.join(out_dir, "sub_r4c_peak_t20_tight.csv"), 12, 22, water_gate=0.11, bldg_gate=0.08),
        ]
        with open(os.path.join(out_dir, "r4c_peak_report.json"), "w", encoding="utf-8") as f:
            json.dump({"submissions": subs}, f, indent=2)
        print("R4C PEAK REPORT:", json.dumps(subs, indent=2), flush=True)

    cleanup_ddp(world_size)


if __name__ == "__main__":
    main()
