"""Round 3-B Kaggle Cloud Kernel: LoveDA-free >20.5k Clean-Taxonomy + Target DACS 560px DINOv2 fine-tune & Bayes calibration."""

from contextlib import nullcontext
import glob
import json
import math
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
import torch.nn as nn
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
    PALETTE_RGB,
    load_ckpt_model,
    postprocess_speckle_mask,
    predict_probs_tta_gpu,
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
    """Loads precomputed target-domain consensus pseudo-labeled tiles from /tmp."""

    def __init__(self, npz_paths: List[str], crop_size: int = 512):
        self.npz_paths = npz_paths
        self.crop_size = int(crop_size)

    def __len__(self) -> int:
        return len(self.npz_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        d = np.load(self.npz_paths[idx])
        img = d["img"]
        msk = d["mask"]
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


def generate_val_pseudo_tiles(
    val_dir: str,
    ckpts: Dict[str, str],
    out_pseudo_dir: str,
    device: torch.device,
) -> Dict:
    """Create 3px boundary-masked consensus pseudo-labels on 100 real target VAL images, preserving dark conifer canopies."""
    os.makedirs(out_pseudo_dir, exist_ok=True)
    m_dino, sz_dino, _ = load_ckpt_model(ckpts["dinov2_base_dpt"], device)
    m_conv, sz_conv, _ = load_ckpt_model(ckpts["convnext_base"], device)

    val_paths = sorted(glob.glob(os.path.join(val_dir, "*.png")))
    k3 = np.ones((3, 3), dtype=np.uint8)
    kept_fracs = []
    cls_kept = np.zeros(4, dtype=np.int64)
    saved_paths = []

    for idx, p in enumerate(val_paths):
        rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        p_dino = predict_probs_tta_gpu([(m_dino, sz_dino, 1.0)], rgb, device=device, use_d4=True, scales=(1.0, 1.25))
        p_conv = predict_probs_tta_gpu([(m_conv, sz_conv, 1.0)], rgb, device=device, use_d4=True, scales=(1.0, 1.25))

        # Suppress ConvNeXt shadow-water false positives by requiring DINOv2 agreement on water/buildings,
        # while trusting ConvNeXt+DINOv2 consensus on dense dark conifer forests!
        blend = 0.62 * p_dino + 0.38 * p_conv
        # Apply mild Bayes prior adjustment before argmax so pseudo-labels have zero shadow-water or boulder-building FPs
        prior = torch.tensor([1.0, 0.55, 0.35, 1.18], device=device, dtype=torch.float32).view(4, 1, 1)
        pred = (blend * prior).argmax(dim=0).to(torch.uint8).cpu().numpy()
        max_p = blend.max(dim=0).values.cpu().numpy()
        p_dino_np = p_dino.cpu().numpy()
        p_conv_np = p_conv.cpu().numpy()

        dil = cv2.dilate(pred, k3, iterations=1)
        ero = cv2.erode(pred, k3, iterations=1)
        interior = (dil == ero)

        keep_other = (pred == 0) & (max_p >= 0.88) & (p_conv_np[3] < 0.45)
        keep_tree = (pred == 3) & ((max_p >= 0.80) | ((p_conv_np[3] >= 0.72) & (p_dino_np[3] >= 0.35)))
        keep_bldg = (pred == 1) & (p_dino_np[1] >= 0.72) & (p_conv_np[1] >= 0.55)
        keep_water = (pred == 2) & (p_dino_np[2] >= 0.78) & (p_conv_np[2] >= 0.55)

        keep = interior & (keep_other | keep_tree | keep_bldg | keep_water)
        pseudo = np.where(keep, pred, 255).astype(np.uint8)
        kept_fracs.append(float(keep.mean()))
        for c in range(4):
            cls_kept[c] += int((pseudo == c).sum())

        out_p = os.path.join(out_pseudo_dir, f"val_pseudo_{idx:03d}.npz")
        np.savez(out_p, img=rgb, mask=pseudo)
        saved_paths.append(out_p)

    del m_dino, m_conv
    torch.cuda.empty_cache()
    tot_k = max(1, int(cls_kept.sum()))
    return {
        "saved_paths": saved_paths,
        "n_val": len(val_paths),
        "mean_kept_frac": round(float(np.mean(kept_fracs)), 4),
        "kept_class_fracs": [round(float(c) / tot_k, 6) for c in cls_kept.tolist()],
    }


def write_csv_from_probs(
    test_paths: List[str],
    test_probs: np.ndarray,
    mult: Sequence[float],
    out_csv: str,
    min_area_b: int = 32,
    min_area_w: int = 64,
) -> Dict:
    m = np.asarray(mult, dtype=np.float32).reshape(4, 1, 1)
    rows = []
    cnts = np.zeros(4, dtype=np.int64)
    present = np.zeros(4, dtype=np.int64)
    for idx, p in enumerate(test_paths):
        stem = os.path.splitext(os.path.basename(p))[0]
        pr = test_probs[idx].astype(np.float32)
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
        "pixel_fractions": [round(float(c) / tot, 6) for c in cnts.tolist()],
        "images_with_class": [int(x) for x in present.tolist()],
    }


def render_r3b_audit(
    test_paths: List[str],
    test_probs: np.ndarray,
    val_dir: str,
    models_gpu0: Sequence[Tuple[torch.nn.Module, int, float]],
    out_png: str,
) -> None:
    target_names = {
        "12737.png", "12736.png", "12939_top_left.png", "0915.png",
        "10004.png", "10053.png", "10125.png", "1263.png", "0210.png",
    }
    chosen: List[Tuple[str, np.ndarray]] = []
    for i, p in enumerate(test_paths):
        if os.path.basename(p) in target_names:
            chosen.append((p, test_probs[i].astype(np.float32)))
    dev = torch.device("cuda:0")
    for vfn in ("0398.png", "0062.png"):
        vp = os.path.join(val_dir, vfn)
        if os.path.exists(vp):
            rgb = cv2.cvtColor(cv2.imread(vp), cv2.COLOR_BGR2RGB)
            pr = predict_probs_tta_gpu(models_gpu0, rgb, device=dev, use_d4=True, scales=(1.0, 1.20)).cpu().numpy()
            chosen.append((vp, pr))

    priors = [
        ("Natural [1, 0.70, 0.50, 1.05]", [1.0, 0.70, 0.50, 1.05], 28, 56),
        ("Bayes Bal [1, 0.50, 0.30, 1.20]", [1.0, 0.50, 0.30, 1.20], 36, 72),
        ("Bayes Strict [1, 0.32, 0.18, 1.30]", [1.0, 0.32, 0.18, 1.30], 48, 96),
    ]
    n_rows = max(1, len(chosen))
    fig, axes = plt.subplots(n_rows, 4, figsize=(15.5, 3.6 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    for r, (img_p, pr) in enumerate(chosen):
        rgb = cv2.cvtColor(cv2.imread(img_p), cv2.COLOR_BGR2RGB)
        tag = "VAL" if "VAL" in img_p else "TEST"
        axes[r, 0].imshow(rgb)
        axes[r, 0].set_title(f"[{tag}] {os.path.basename(img_p)} (Raw RGB)", fontsize=8.5, fontweight="bold")
        axes[r, 0].axis("off")

        for c_idx, (title, mult, mb, mw) in enumerate(priors):
            m_arr = np.asarray(mult, dtype=np.float32).reshape(4, 1, 1)
            cls_m = postprocess_speckle_mask((pr * m_arr).argmax(axis=0).astype(np.uint8), mb, mw)
            blend = (0.46 * rgb + 0.54 * PALETTE_RGB[cls_m]).astype(np.uint8)
            axes[r, 1 + c_idx].imshow(blend)
            axes[r, 1 + c_idx].set_title(title, fontsize=8.5)
            axes[r, 1 + c_idx].axis("off")

    plt.tight_layout()
    plt.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = "/kaggle/working"
    shard_dir = "/tmp/gc_shards"
    pseudo_dir = "/tmp/gc_val_pseudo"
    ready_file = "/tmp/gc_shards/r3b_ready.json"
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
        train_recs, val_recs, summary = prepare_contiguous_shards(
            mounts, shard_dir=shard_dir, val_ratio=0.065, seed=42, max_workers=4, target_lab_stats=target_stats
        )
        clean_train = [r for r in train_recs if r.get("dataset") in ("openearthmap", "landcoverai", "isprs")]
        clean_val = [r for r in val_recs if r.get("dataset") in ("openearthmap", "landcoverai", "isprs")]
        assert len(clean_train) >= 20000, f"Expected >=20,000 pure clean-taxonomy tiles, got {len(clean_train)}"
        pseudo_info = generate_val_pseudo_tiles(mounts["val_dir"], ckpts, pseudo_dir, dev_init)
        print(
            f"Prepared R3B data in {time.perf_counter()-t0:.1f}s: clean_train={len(clean_train)}, "
            f"clean_val={len(clean_val)}, pseudo={pseudo_info['mean_kept_frac']} ({pseudo_info['kept_class_fracs']})",
            flush=True,
        )
        tmp_r = ready_file + ".tmp"
        with open(tmp_r, "w", encoding="utf-8") as f:
            json.dump({"pseudo_info": pseudo_info}, f)
        os.replace(tmp_r, ready_file)
    else:
        while not os.path.exists(ready_file):
            time.sleep(1.0)
        with open(os.path.join(shard_dir, "index.json"), "r", encoding="utf-8") as f:
            cached = json.load(f)
        train_recs, val_recs = cached["train_recs"], cached["val_recs"]
        clean_train = [r for r in train_recs if r.get("dataset") in ("openearthmap", "landcoverai", "isprs")]
        clean_val = [r for r in val_recs if r.get("dataset") in ("openearthmap", "landcoverai", "isprs")]
        with open(ready_file, "r", encoding="utf-8") as f:
            pseudo_info = json.load(f)["pseudo_info"]

    # 1. DDP 2-Epoch 560x560 Clean-Taxonomy + Target-DACS Fine-Tune of DINOv2-Reg4-DPT (unskewed symmetric Global Dice + Lovasz!)
    rank, local_rank, world_size = setup_ddp()
    device = torch.device(f"cuda:{local_rank}")
    train_sz = 560  # 40x40 patch14 token grid via dynamic_img_size=True!
    batch_per_gpu = 6
    grad_accum = 3  # effective global batch = 36

    ds_clean = GroundCoverCloudDataset(clean_train, img_size=train_sz, is_train=True, use_gpu_aug=True)
    ds_pseudo = DiskPseudoDataset(pseudo_info["saved_paths"], crop_size=512)
    train_ds = ConcatDataset([ds_clean, ds_pseudo, ds_pseudo, ds_pseudo, ds_pseudo])
    val_ds = GroundCoverCloudDataset(clean_val, img_size=train_sz, is_train=False, use_gpu_aug=True)

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False)
    train_loader = DataLoader(train_ds, batch_size=batch_per_gpu, sampler=train_sampler, num_workers=2, pin_memory=True, drop_last=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=batch_per_gpu, sampler=val_sampler, num_workers=2, pin_memory=True)

    base_ckpt = torch.load(ckpts["dinov2_base_dpt"], map_location=device)
    model = build_model("dinov2_base_dpt", num_classes=4, pretrained=False, img_size=int(base_ckpt["img_size"])).to(device)
    model.load_state_dict(base_ckpt["state_dict"])
    model = model.float().to(memory_format=torch.channels_last)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    ema = ModelEMA(model, decay=0.994, device=device)
    # Unskewed, mildly balanced weights + symmetric Soft-Dice (alpha=0.5, beta=0.5) to remove prior-inflation halos!
    criterion = FusedWeightedCEGlobalDiceLoss(
        class_weights=(1.0, 1.25, 1.35, 1.05),
        ce_weight=0.40,
        dice_weight=0.60,
        use_ddp=(world_size > 1),
        tversky_alpha=(0.5, 0.5, 0.5, 0.5),
        tversky_beta=(0.5, 0.5, 0.5, 0.5),
    ).to(device)

    raw_m = model.module if hasattr(model, "module") else model
    optimizer = torch.optim.AdamW(make_param_groups(raw_m, head_lr=1.2e-4, backbone_lr=2.0e-5, weight_decay=1e-2), fused=True)
    epochs = 2
    opt_steps_per_ep = max(1, (len(train_loader) + grad_accum - 1) // grad_accum)
    total_opt_steps = epochs * opt_steps_per_ep
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * float(s) / float(max(1, total_opt_steps)))),
    )
    scaler = torch.amp.GradScaler("cuda")

    best_dice = -1.0
    clean_ckpt_path = os.path.join(out_dir, "best_dinov2_clean560.pt")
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
                img_u8,
                msk_u8,
                target_lab_stats=target_stats,
                is_train=True,
                classmix_prob=0.18,
                target_color_prob=0.60,
                out_size=train_sz,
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
            print(f"[dinov2_clean560] Ep {ep}/{epochs} | {json.dumps(row)}", flush=True)
            if val_m["mean_dice"] >= best_dice:
                best_dice = val_m["mean_dice"]
                sd = {k: v.half().cpu() if v.dtype.is_floating_point else v.cpu() for k, v in ema.ema.state_dict().items()}
                torch.save({"arch": "dinov2_base_dpt", "img_size": int(base_ckpt["img_size"]), "infer_size": train_sz, "state_dict": sd, "val_metrics": row}, clean_ckpt_path)

    del model, ema, optimizer, scaler
    torch.cuda.empty_cache()
    if world_size > 1:
        dist.barrier()

    # 2. Zero-GIL Dual-Process Multi-Scale 8-D4 TTA Inference across all 946 Test Images!
    m_clean560, _, _ = load_ckpt_model(clean_ckpt_path, device)
    m_dino518, sz_d518, _ = load_ckpt_model(ckpts["dinov2_base_dpt"], device)
    m_conv512, sz_c512, _ = load_ckpt_model(ckpts["convnext_base"], device)

    # Ensemble weights: 0.56 * LoveDA-free DINOv2-Clean560 + 0.24 * DINOv2-518 + 0.20 * ConvNeXt-Base
    ens_models = [
        (m_clean560, 560, 0.56),
        (m_dino518, sz_d518, 0.24),
        (m_conv512, sz_c512, 0.20),
    ]

    test_paths = sorted(glob.glob(os.path.join(mounts["test_dir"], "*.png")))
    my_indices = list(range(rank, len(test_paths), world_size))
    my_probs = np.empty((len(my_indices), 4, 512, 512), dtype=np.float16)

    t_inf = time.perf_counter()
    with torch.cuda.device(device):
        for slot, idx in enumerate(my_indices):
            rgb = cv2.cvtColor(cv2.imread(test_paths[idx]), cv2.COLOR_BGR2RGB)
            pr = predict_probs_tta_gpu(ens_models, rgb, device=device, use_d4=True, scales=(0.875, 1.0, 1.20))
            if pr.shape[-2] != 512 or pr.shape[-1] != 512:
                pr = torch.nn.functional.interpolate(pr.unsqueeze(0), size=(512, 512), mode="bilinear", align_corners=False)[0]
            my_probs[slot] = pr.half().cpu().numpy()

    rank_shard_file = f"/tmp/r3b_test_probs_rank{rank}.npy"
    np.save(rank_shard_file, my_probs)
    if world_size > 1:
        dist.barrier()

    if rank == 0:
        print(f"Dual-process 72-view TTA finished in {time.perf_counter()-t_inf:.1f}s!", flush=True)
        full_probs = np.empty((len(test_paths), 4, 512, 512), dtype=np.float16)
        for r_id in range(world_size):
            r_idxs = list(range(r_id, len(test_paths), world_size))
            full_probs[r_idxs] = np.load(f"/tmp/r3b_test_probs_rank{r_id}.npy")

        render_r3b_audit(
            test_paths,
            full_probs,
            mounts["val_dir"],
            ens_models,
            os.path.join(out_dir, "visual_audit_r3b_clean560.png"),
        )

        subs = [
            write_csv_from_probs(test_paths, full_probs, [1.0, 0.70, 0.50, 1.05], os.path.join(out_dir, "sub_r3b_clean_natural.csv"), 28, 56),
            write_csv_from_probs(test_paths, full_probs, [1.0, 0.50, 0.30, 1.20], os.path.join(out_dir, "sub_r3b_bayes_balanced.csv"), 36, 72),
            write_csv_from_probs(test_paths, full_probs, [1.0, 0.32, 0.18, 1.30], os.path.join(out_dir, "sub_r3b_bayes_strictrare.csv"), 48, 96),
        ]
        report = {
            "n_clean_train": len(clean_train),
            "n_clean_val": len(clean_val),
            "pseudo_info": pseudo_info,
            "history": history,
            "submissions": subs,
        }
        with open(os.path.join(out_dir, "r3b_clean560_report.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print("R3B REPORT:", json.dumps(report, indent=2), flush=True)

    cleanup_ddp(world_size)


if __name__ == "__main__":
    main()
