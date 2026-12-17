"""Round 4-B Kaggle Cloud Kernel: LoveDA-free >20.5k Clean-Taxonomy + 4-Teacher Target DACS Swin-Clean512 Specialist & 5-Checkpoint 1:1 Tiled Final."""

from contextlib import nullcontext
import glob
import json
import math
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from src.data.datasets_cloud import (
    GroundCoverCloudDataset,
    compute_target_lab_stats,
    discover_input_mounts,
    prepare_contiguous_shards,
)
from src.engine.infer_calibrate import (
    load_ckpt_model,
    postprocess_speckle_mask,
    predict_probs_tiled_1to1_gpu,
)
from src.engine.train_ddp import (
    ModelEMA,
    cleanup_ddp,
    evaluate_validation,
    make_param_groups,
    setup_ddp,
)
from src.models.architectures import build_model
from src.ops.fast_rle import rle_encode_multiclass_fast
from src.ops.gpu_aug import gpu_batch_augment
from src.ops.triton_seg_ops import (
    FusedWeightedCEGlobalDiceLoss,
    gpu_u8_to_fp16_norm_color,
    lovasz_softmax_loss,
)


class DiskPseudoDataset(Dataset):
    def __init__(self, npz_paths: List[str], crop_size: int = 512):
        self.npz_paths = npz_paths
        self.crop_size = int(crop_size)

    def __len__(self) -> int:
        return len(self.npz_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        d = np.load(self.npz_paths[idx])
        img, msk = d["img"], d["mask"]
        if img.shape[0] != self.crop_size or img.shape[1] != self.crop_size:
            img = cv2.resize(img, (self.crop_size, self.crop_size), interpolation=cv2.INTER_LINEAR)
            msk = cv2.resize(msk, (self.crop_size, self.crop_size), interpolation=cv2.INTER_NEAREST)
        return torch.from_numpy(np.ascontiguousarray(img)), torch.from_numpy(np.ascontiguousarray(msk))


def find_ckpts(input_root: str = "/kaggle/input") -> Dict[str, str]:
    ckpts: Dict[str, str] = {}
    for root, _, files in os.walk(input_root):
        for fn in sorted(files):
            if fn.startswith("best_") and fn.endswith(".pt"):
                ckpts[fn[len("best_"):-3]] = os.path.join(root, fn)
    return ckpts


def generate_4teacher_val_pseudo(
    val_dir: str,
    ckpts: Dict[str, str],
    out_pseudo_dir: str,
    device: torch.device,
) -> Dict:
    """Create ultra-clean 4-Teacher 1:1-Tiled consensus pseudo-labels on the 100 real target VAL images."""
    os.makedirs(out_pseudo_dir, exist_ok=True)
    m_c560, _, _ = load_ckpt_model(ckpts["dinov2_clean560"], device)
    m_swin, sz_swin, _ = load_ckpt_model(ckpts["swin_base"], device)
    m_d518, sz_d518, _ = load_ckpt_model(ckpts["dinov2_base_dpt"], device)
    m_conv, sz_conv, _ = load_ckpt_model(ckpts["convnext_base"], device)

    teachers = [
        (m_c560, 560, 0.40),
        (m_swin, sz_swin, 0.26),
        (m_d518, sz_d518, 0.19),
        (m_conv, sz_conv, 0.15),
    ]
    val_paths = sorted(glob.glob(os.path.join(val_dir, "*.png")))
    k3 = np.ones((3, 3), dtype=np.uint8)
    prior = torch.tensor([1.0, 0.62, 0.42, 0.60], device=device, dtype=torch.float32).view(4, 1, 1)
    saved_paths = []
    kept_fracs = []

    with torch.cuda.device(device):
        for idx, p in enumerate(val_paths):
            rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            pr = predict_probs_tiled_1to1_gpu(teachers, rgb, device=device, use_d4=True, small_scales=(1.0, 1.22))
            pred = (pr * prior).argmax(dim=0).to(torch.uint8).cpu().numpy()
            max_p = pr.max(dim=0).values.cpu().numpy()

            dil = cv2.dilate(pred, k3, iterations=1)
            ero = cv2.erode(pred, k3, iterations=1)
            keep = (dil == ero) & ((max_p >= 0.86) | (((pred == 1) | (pred == 2)) & (max_p >= 0.74)))
            pseudo = np.where(keep, pred, 255).astype(np.uint8)
            kept_fracs.append(float(keep.mean()))

            # For >=720px VAL images, emit 2x2 native 512x512 tiles so 1:1 GSD detail enters training!
            h, w = rgb.shape[:2]
            if max(h, w) >= 720 and min(h, w) >= 512:
                for q_i, (y0, x0) in enumerate([(0, 0), (0, w - 512), (h - 512, 0), (h - 512, w - 512)]):
                    out_p = os.path.join(out_pseudo_dir, f"val_pseudo_{idx:03d}_q{q_i}.npz")
                    np.savez(out_p, img=rgb[y0:y0 + 512, x0:x0 + 512], mask=pseudo[y0:y0 + 512, x0:x0 + 512])
                    saved_paths.append(out_p)
            else:
                out_p = os.path.join(out_pseudo_dir, f"val_pseudo_{idx:03d}.npz")
                np.savez(out_p, img=rgb, mask=pseudo)
                saved_paths.append(out_p)

    del m_c560, m_swin, m_d518, m_conv
    torch.cuda.empty_cache()
    return {"saved_paths": saved_paths, "n_pseudo_tiles": len(saved_paths), "mean_kept": round(float(np.mean(kept_fracs)), 4)}


def write_csv_5ckpt(
    test_paths: List[str],
    probs_map: Dict[int, torch.Tensor],
    sup_map: Dict[int, torch.Tensor],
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
        area_scale = max(1.0, (pr.shape[1] * pr.shape[2]) / (512.0 * 512.0))
        cls_mask = postprocess_speckle_mask(cls_mask, int(round(min_area_b * area_scale)), int(round(min_area_w * area_scale)))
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
        "water_gate": water_gate,
        "bldg_gate": bldg_gate,
        "pixel_fractions": [round(float(c) / tot, 6) for c in cnts.tolist()],
        "images_with_class": [int(x) for x in present.tolist()],
    }


def main() -> None:
    out_dir = "/kaggle/working"
    shard_dir = "/tmp/gc_shards"
    pseudo_dir = "/tmp/gc_val_pseudo_r4b"
    ready_file = "/tmp/gc_shards/r4b_ready.json"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(shard_dir, exist_ok=True)

    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dev_init = torch.device(f"cuda:{local_rank}")

    mounts = discover_input_mounts("/kaggle/input")
    ckpts = find_ckpts("/kaggle/input")
    target_stats = compute_target_lab_stats(mounts["val_dir"], mounts["test_dir"])

    if rank == 0:
        t0 = time.perf_counter()
        train_recs, val_recs, _ = prepare_contiguous_shards(
            mounts, shard_dir=shard_dir, val_ratio=0.065, seed=42, max_workers=4, target_lab_stats=target_stats
        )
        clean_train = [r for r in train_recs if r.get("dataset") in ("openearthmap", "landcoverai", "isprs")]
        clean_val = [r for r in val_recs if r.get("dataset") in ("openearthmap", "landcoverai", "isprs")]
        assert len(clean_train) >= 20000
        pseudo_info = generate_4teacher_val_pseudo(mounts["val_dir"], ckpts, pseudo_dir, dev_init)
        print(f"R4B Data ready in {time.perf_counter()-t0:.1f}s: clean_train={len(clean_train)}, pseudo={pseudo_info}", flush=True)
        with open(ready_file + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"pseudo_info": pseudo_info}, f)
        os.replace(ready_file + ".tmp", ready_file)
    else:
        while not os.path.exists(ready_file):
            time.sleep(1.0)
        with open(os.path.join(shard_dir, "index.json"), "r", encoding="utf-8") as f:
            cached = json.load(f)
        clean_train = [r for r in cached["train_recs"] if r.get("dataset") in ("openearthmap", "landcoverai", "isprs")]
        clean_val = [r for r in cached["val_recs"] if r.get("dataset") in ("openearthmap", "landcoverai", "isprs")]
        with open(ready_file, "r", encoding="utf-8") as f:
            pseudo_info = json.load(f)["pseudo_info"]

    # 1. Fast 2-Epoch Clean-20.5k + 4-Teacher DACS Fine-Tune of Swin-Base (~28 minutes on 2x T4!)
    rank, local_rank, world_size = setup_ddp()
    device = torch.device(f"cuda:{local_rank}")
    train_sz = 512
    batch_per_gpu = 8
    grad_accum = 2

    ds_clean = GroundCoverCloudDataset(clean_train, img_size=train_sz, is_train=True, use_gpu_aug=True)
    ds_pseudo = DiskPseudoDataset(pseudo_info["saved_paths"], crop_size=512)
    train_ds = ConcatDataset([ds_clean, ds_pseudo, ds_pseudo, ds_pseudo, ds_pseudo])
    val_ds = GroundCoverCloudDataset(clean_val, img_size=train_sz, is_train=False, use_gpu_aug=True)

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False)
    train_loader = DataLoader(train_ds, batch_size=batch_per_gpu, sampler=train_sampler, num_workers=2, pin_memory=True, drop_last=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=batch_per_gpu, sampler=val_sampler, num_workers=2, pin_memory=True)

    base_swin = torch.load(ckpts["swin_base"], map_location=device)
    model = build_model("swin_base", num_classes=4, pretrained=False, img_size=int(base_swin["img_size"])).to(device)
    model.load_state_dict(base_swin["state_dict"])
    model = model.float().to(memory_format=torch.channels_last)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    ema = ModelEMA(model, decay=0.994, device=device)
    criterion = FusedWeightedCEGlobalDiceLoss(
        class_weights=(1.0, 1.25, 1.35, 1.05),
        ce_weight=0.40,
        dice_weight=0.60,
        use_ddp=(world_size > 1),
        tversky_alpha=(0.5, 0.5, 0.5, 0.5),
        tversky_beta=(0.5, 0.5, 0.5, 0.5),
    ).to(device)

    raw_m = model.module if hasattr(model, "module") else model
    optimizer = torch.optim.AdamW(make_param_groups(raw_m, head_lr=1.5e-4, backbone_lr=3.5e-5, weight_decay=1e-2), fused=True)
    epochs = 2
    opt_steps_per_ep = max(1, (len(train_loader) + grad_accum - 1) // grad_accum)
    total_opt_steps = epochs * opt_steps_per_ep
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * float(s) / float(max(1, total_opt_steps)))),
    )
    scaler = torch.amp.GradScaler("cuda")

    best_dice = -1.0
    swin_clean_ckpt = os.path.join(out_dir, "best_swin_clean512.pt")
    history = []

    for ep in range(1, epochs + 1):
        train_sampler.set_epoch(ep)
        model.train()
        t_ep = time.perf_counter()
        loss_acc, n_st = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        total_micro = len(train_loader)

        for step_idx, (img_u8, msk_u8) in enumerate(train_loader):
            is_upd = ((step_idx + 1) % grad_accum == 0) or ((step_idx + 1) == total_micro)
            img_u8 = img_u8.to(device, non_blocking=True)
            msk_u8 = msk_u8.to(device, non_blocking=True)
            img_u8, y_u8, c_mats, c_bias = gpu_batch_augment(
                img_u8, msk_u8, target_lab_stats=target_stats, is_train=True, classmix_prob=0.18, target_color_prob=0.60, out_size=train_sz
            )
            x = gpu_u8_to_fp16_norm_color(img_u8, c_mats, c_bias, dtype=torch.float16)
            sync_ctx = model.no_sync() if (world_size > 1 and not is_upd) else nullcontext()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(x)
                    base_l = criterion(logits, y_u8)
                    lov_l = lovasz_softmax_loss(torch.softmax(logits.float(), dim=1), y_u8, ignore=255)
                    raw_l = 0.45 * base_l + 0.55 * lov_l
                scaler.scale(raw_l / float(grad_accum)).backward()

            if is_upd:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                ema.update(model)

            loss_acc += float(raw_l.detach().item())
            n_st += 1

        dt = time.perf_counter() - t_ep
        val_m = evaluate_validation(ema.ema, val_loader, device, world_size, img_size=train_sz, rank=rank)
        if rank == 0:
            row = {
                "epoch": ep,
                "train_loss": round(loss_acc / max(1, n_st), 4),
                "clean_val_mean_dice": round(val_m["mean_dice"], 5),
                "clean_val_per_class": [round(v, 5) for v in val_m["per_class_dice"]],
                "sec": round(dt, 1),
                "imgs_per_sec": round((n_st * batch_per_gpu * world_size) / max(dt, 1e-3), 1),
            }
            history.append(row)
            print(f"[swin_clean512] Ep {ep}/{epochs} | {json.dumps(row)}", flush=True)
            if val_m["mean_dice"] >= best_dice:
                best_dice = val_m["mean_dice"]
                sd = {k: v.half().cpu() if v.dtype.is_floating_point else v.cpu() for k, v in ema.ema.state_dict().items()}
                torch.save({"arch": "swin_base", "img_size": train_sz, "state_dict": sd, "val_metrics": row}, swin_clean_ckpt)

    del model, ema, optimizer, scaler
    torch.cuda.empty_cache()
    if world_size > 1:
        dist.barrier()

    # 2. Grand 5-Checkpoint 3-Family 1:1-Tiled Ensemble across all 946 Test Images!
    m_swin_c, _, _ = load_ckpt_model(swin_clean_ckpt, device)
    m_dino_c, _, _ = load_ckpt_model(ckpts["dinov2_clean560"], device)
    m_swin_b, sz_sb, _ = load_ckpt_model(ckpts["swin_base"], device)
    m_dino_b, sz_db, _ = load_ckpt_model(ckpts["dinov2_base_dpt"], device)
    m_conv_b, sz_cb, _ = load_ckpt_model(ckpts["convnext_base"], device)

    dino_grp = [(m_dino_c, 560, 0.72), (m_dino_b, sz_db, 0.28)]
    swin_conv_grp = [(m_swin_c, 512, 0.52), (m_swin_b, sz_sb, 0.24), (m_conv_b, sz_cb, 0.24)]

    test_paths = sorted(glob.glob(os.path.join(mounts["test_dir"], "*.png")))
    my_indices = list(range(rank, len(test_paths), world_size))
    my_probs: Dict[int, torch.Tensor] = {}
    my_sup: Dict[int, torch.Tensor] = {}

    t_inf = time.perf_counter()
    with torch.cuda.device(device):
        for idx in my_indices:
            rgb = cv2.cvtColor(cv2.imread(test_paths[idx]), cv2.COLOR_BGR2RGB)
            p_dino = predict_probs_tiled_1to1_gpu(dino_grp, rgb, device=device, use_d4=True, small_scales=(1.0, 1.22))
            p_swco = predict_probs_tiled_1to1_gpu(swin_conv_grp, rgb, device=device, use_d4=True, small_scales=(1.0, 1.22))
            p_ens = 0.52 * p_dino + 0.48 * p_swco
            my_probs[idx] = p_ens.half().cpu()
            my_sup[idx] = torch.minimum(p_dino[1:3], p_swco[1:3]).half().cpu()

    torch.save({"probs": my_probs, "sup": my_sup}, f"/tmp/r4b_rank{rank}.pt")
    if world_size > 1:
        dist.barrier()

    if rank == 0:
        print(f"R4B 5-Ckpt 1:1 Tiled inference finished in {time.perf_counter()-t_inf:.1f}s!", flush=True)
        full_p: Dict[int, torch.Tensor] = {}
        full_s: Dict[int, torch.Tensor] = {}
        for r_id in range(world_size):
            part = torch.load(f"/tmp/r4b_rank{r_id}.pt", map_location="cpu")
            full_p.update(part["probs"])
            full_s.update(part["sup"])

        subs = [
            write_csv_5ckpt(test_paths, full_p, full_s, [1.0, 0.62, 0.42, 0.68], os.path.join(out_dir, "sub_r4b_5ckpt_m68.csv"), 20, 44, 0.0, 0.0),
            write_csv_5ckpt(test_paths, full_p, full_s, [1.0, 0.65, 0.44, 0.54], os.path.join(out_dir, "sub_r4b_5ckpt_m54.csv"), 20, 44, 0.0, 0.0),
            write_csv_5ckpt(test_paths, full_p, full_s, [1.0, 0.68, 0.45, 0.42], os.path.join(out_dir, "sub_r4b_5ckpt_m42.csv"), 20, 44, 0.0, 0.0),
            write_csv_5ckpt(test_paths, full_p, full_s, [1.0, 0.65, 0.44, 0.56], os.path.join(out_dir, "sub_r4b_5ckpt_consensus.csv"), 20, 44, water_gate=0.14, bldg_gate=0.12),
        ]
        with open(os.path.join(out_dir, "r4b_final_report.json"), "w", encoding="utf-8") as f:
            json.dump({"history": history, "submissions": subs}, f, indent=2)
        print("R4B FINAL REPORT:", json.dumps(subs, indent=2), flush=True)

    cleanup_ddp(world_size)


if __name__ == "__main__":
    main()
