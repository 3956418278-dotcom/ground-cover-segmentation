"""Round 4-D Kaggle Cloud Kernel: DINOv2-Dominant (70% DINOv2-Clean560/518 + 22% Swin-Base + 8% ConvNeXt) 1:1-Tiled Pareto Synthesis."""

import glob
import json
import os
import time
from typing import Dict, List, Sequence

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


def write_csv_pareto(
    test_paths: List[str],
    probs_map: Dict[int, torch.Tensor],
    sup_map: Dict[int, torch.Tensor],
    mult: Sequence[float],
    out_csv: str,
    min_area_b: int = 10,
    min_area_w: int = 18,
    water_gate: float = 0.10,
) -> Dict:
    rows = []
    cnts = np.zeros(4, dtype=np.int64)
    present = np.zeros(4, dtype=np.int64)
    m_arr = np.asarray(mult, dtype=np.float32).reshape(4, 1, 1)

    for idx, p in enumerate(test_paths):
        stem = os.path.splitext(os.path.basename(p))[0]
        pr = probs_map[idx].float().numpy()
        adj = pr * m_arr
        if water_gate > 0.0:
            sup_w = sup_map[idx].float().numpy()
            adj[2] = np.where(sup_w >= water_gate, adj[2], 0.0)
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

    m_dino_c, _, _ = load_ckpt_model(ckpts["dinov2_clean560"], device)
    m_dino_b, sz_db, _ = load_ckpt_model(ckpts["dinov2_base_dpt"], device)
    m_swin_b, sz_sb, _ = load_ckpt_model(ckpts["swin_base"], device)
    m_conv_b, sz_cb, _ = load_ckpt_model(ckpts["convnext_base"], device)

    # 70% DINOv2 (0.45 Clean560 + 0.25 Base518) + 30% Swin/ConvNeXt (0.22 Swin-Base + 0.08 ConvNeXt-Base)
    dino_grp = [(m_dino_c, 560, 0.643), (m_dino_b, sz_db, 0.357)]
    swco_grp = [(m_swin_b, sz_sb, 0.733), (m_conv_b, sz_cb, 0.267)]

    test_paths = sorted(glob.glob(os.path.join(mounts["test_dir"], "*.png")))
    my_indices = list(range(rank, len(test_paths), world_size))
    my_probs: Dict[int, torch.Tensor] = {}
    my_sup_w: Dict[int, torch.Tensor] = {}

    t0 = time.perf_counter()
    with torch.cuda.device(device):
        for idx in my_indices:
            rgb = cv2.cvtColor(cv2.imread(test_paths[idx]), cv2.COLOR_BGR2RGB)
            p_dino = predict_probs_tiled_1to1_gpu(dino_grp, rgb, device=device, use_d4=True, small_scales=(0.875, 1.0, 1.25))
            p_swco = predict_probs_tiled_1to1_gpu(swco_grp, rgb, device=device, use_d4=True, small_scales=(0.875, 1.0, 1.25))
            p_ens = 0.70 * p_dino + 0.30 * p_swco
            my_probs[idx] = p_ens.half().cpu()
            my_sup_w[idx] = torch.minimum(p_dino[2], p_swco[2]).half().cpu()

    torch.save({"probs": my_probs, "sup_w": my_sup_w}, f"/tmp/r4d_rank{rank}.pt")
    if world_size > 1:
        dist.barrier()

    if rank == 0:
        print(f"R4D 3-Scale + 1:1 Tiled DINO-Dominant inference finished in {time.perf_counter()-t0:.1f}s!", flush=True)
        full_p: Dict[int, torch.Tensor] = {}
        full_sw: Dict[int, torch.Tensor] = {}
        for r_id in range(world_size):
            part = torch.load(f"/tmp/r4d_rank{r_id}.pt", map_location="cpu")
            full_p.update(part["probs"])
            full_sw.update(part["sup_w"])

        subs = [
            write_csv_pareto(test_paths, full_p, full_sw, [1.0, 0.82, 0.50, 0.38], os.path.join(out_dir, "sub_r4d_pareto_t38.csv"), 10, 18, water_gate=0.10),
            write_csv_pareto(test_paths, full_p, full_sw, [1.0, 0.85, 0.52, 0.32], os.path.join(out_dir, "sub_r4d_pareto_t32.csv"), 10, 18, water_gate=0.10),
            write_csv_pareto(test_paths, full_p, full_sw, [1.0, 0.82, 0.50, 0.36], os.path.join(out_dir, "sub_r4d_pareto_nogate.csv"), 10, 18, water_gate=0.0),
        ]
        with open(os.path.join(out_dir, "r4d_pareto_report.json"), "w", encoding="utf-8") as f:
            json.dump({"submissions": subs}, f, indent=2)
        print("R4D REPORT:", json.dumps(subs, indent=2), flush=True)

    cleanup_ddp(world_size)


if __name__ == "__main__":
    main()
