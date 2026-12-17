"""DDP FP16 AMP Two-Stage training loop, GPU batch augs, fused AdamW, EMA, and profiler harness."""

from contextlib import nullcontext
import copy
import gc
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from src.data.datasets_cloud import (
    DistributedWeightedSampler,
    GroundCoverCloudDataset,
    make_stage2_domain_weights,
)
from src.models.architectures import build_model
from src.ops.gpu_aug import gpu_batch_augment
from src.ops.triton_seg_ops import (
    FusedWeightedCEGlobalDiceLoss,
    dice_from_confusion_matrix,
    gpu_u8_to_fp16_norm_color,
    gpu_uint8_to_fp16_normalize,
    inspect_triton_compile_info,
    lovasz_softmax_loss,
    update_confusion_matrix,
)


class ModelEMA:
    """Exponential moving average of trainable weights with direct BN buffer sync and warmup ramp."""

    def __init__(self, model: nn.Module, decay: float = 0.995, device: Optional[torch.device] = None):
        raw = model.module if hasattr(model, "module") else model
        self.ema = copy.deepcopy(raw).float().eval()
        if device is not None:
            self.ema = self.ema.to(device).to(memory_format=torch.channels_last)
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + float(self.updates)) / (10.0 + float(self.updates)))
        raw = model.module if hasattr(model, "module") else model
        for ema_p, src_p in zip(self.ema.parameters(), raw.parameters()):
            if ema_p.dtype.is_floating_point:
                ema_p.mul_(d).add_(src_p.detach().float(), alpha=1.0 - d)
            else:
                ema_p.copy_(src_p.detach())
        for ema_b, src_b in zip(self.ema.buffers(), raw.buffers()):
            ema_b.copy_(src_b.detach())


def setup_ddp() -> Tuple[int, int, int]:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        return rank, local_rank, world_size
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    return 0, 0, 1


def cleanup_ddp(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def make_param_groups(model: nn.Module, head_lr: float, backbone_lr: float, weight_decay: float = 1e-2) -> List[Dict]:
    bb_decay, bb_no_decay, hd_decay, hd_no_decay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = (p.ndim <= 1) or name.endswith(".bias") or ("norm" in name.lower())
        if name.startswith("backbone."):
            (bb_no_decay if is_no_decay else bb_decay).append(p)
        else:
            (hd_no_decay if is_no_decay else hd_decay).append(p)
    groups = []
    if bb_decay:
        groups.append({"params": bb_decay, "lr": backbone_lr, "weight_decay": weight_decay})
    if bb_no_decay:
        groups.append({"params": bb_no_decay, "lr": backbone_lr, "weight_decay": 0.0})
    if hd_decay:
        groups.append({"params": hd_decay, "lr": head_lr, "weight_decay": weight_decay})
    if hd_no_decay:
        groups.append({"params": hd_no_decay, "lr": head_lr, "weight_decay": 0.0})
    return groups


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    world_size: int,
    img_size: int = 512,
    save_oof_path: Optional[str] = None,
    rank: int = 0,
) -> Dict:
    model.eval()
    cm = torch.zeros((4, 4), dtype=torch.int64, device=device)
    oof_probs: List[np.ndarray] = []
    oof_tgts: List[np.ndarray] = []

    for img_u8, msk_u8 in val_loader:
        img_u8 = img_u8.to(device, non_blocking=True)
        msk_u8 = msk_u8.to(device, non_blocking=True)
        img_u8, msk_u8, c_mats, c_bias = gpu_batch_augment(img_u8, msk_u8, is_train=False, out_size=img_size)
        x = gpu_u8_to_fp16_norm_color(img_u8, c_mats, c_bias, dtype=torch.float16)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        update_confusion_matrix(logits, msk_u8, cm)

        if save_oof_path and world_size == 1:
            probs = torch.softmax(logits.float(), dim=1)
            probs_ds = torch.nn.functional.interpolate(probs, size=(128, 128), mode="bilinear", align_corners=False)
            msk_ds = torch.nn.functional.interpolate(
                msk_u8.unsqueeze(1).float(), size=(128, 128), mode="nearest"
            ).squeeze(1).to(torch.uint8)
            oof_probs.append(probs_ds.half().cpu().numpy())
            oof_tgts.append(msk_ds.cpu().numpy())

    if world_size > 1 and dist.is_initialized():
        dist.all_reduce(cm, op=dist.ReduceOp.SUM)

    per_cls, mean_dice = dice_from_confusion_matrix(cm)
    if save_oof_path and world_size == 1 and rank == 0 and oof_probs:
        np.savez_compressed(
            save_oof_path,
            probs=np.concatenate(oof_probs, axis=0),
            targets=np.concatenate(oof_tgts, axis=0),
        )
    return {
        "mean_dice": mean_dice,
        "per_class_dice": [float(v) for v in per_cls.cpu().tolist()],
        "confusion_matrix": cm.cpu().tolist(),
    }


def benchmark_triton_vs_eager(
    train_recs: List[Dict],
    target_lab_stats: Optional[Dict] = None,
    arch: str = "convnext_base",
    img_size: int = 512,
    batch_size_per_gpu: int = 8,
    steps: int = 24,
) -> Dict:
    """Leak-free real-hardware profiler trial comparing eager CPU-aug/PyTorch-loss vs Neon GPU-aug/Triton-fused."""
    device = torch.device("cuda:0")
    subset = train_recs[: max(256, batch_size_per_gpu * 32)]
    results: Dict[str, Dict] = {"triton_compile_info": inspect_triton_compile_info(device)}

    for mode in ("eager_pytorch_baseline", "neon_fused_triton_gpu_pipeline"):
        use_neon = mode == "neon_fused_triton_gpu_pipeline"
        ds = GroundCoverCloudDataset(
            subset,
            img_size=img_size,
            is_train=True,
            target_lab_samples=(None if use_neon else (target_lab_stats or {}).get("val_lab_samples", [])),
            use_gpu_aug=use_neon,
        )
        loader = DataLoader(
            ds,
            batch_size=batch_size_per_gpu,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            drop_last=True,
        )

        model = None
        opt = None
        scaler = None
        crit = None
        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

            model = build_model(arch, num_classes=4, pretrained=False, img_size=img_size).to(device)
            if use_neon:
                model = model.to(memory_format=torch.channels_last)
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=2e-4, fused=use_neon)
            scaler = torch.amp.GradScaler("cuda")
            crit = FusedWeightedCEGlobalDiceLoss(
                use_ddp=False,
                force_pytorch=(not use_neon),
                tversky_alpha=(0.5, 0.45, 0.45, 0.5),
                tversky_beta=(0.5, 0.55, 0.55, 0.5),
            ).to(device)

            it = iter(loader)
            for _ in range(5):
                try:
                    img_u8, msk_u8 = next(it)
                except StopIteration:
                    it = iter(loader)
                    img_u8, msk_u8 = next(it)
                opt.zero_grad(set_to_none=True)
                if not use_neon:
                    x = img_u8.permute(0, 3, 1, 2).float().to(device) / 255.0
                    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
                    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
                    x = (x - mean) / std
                    y = msk_u8.long().to(device)
                else:
                    img_u8 = img_u8.to(device, non_blocking=True)
                    msk_u8 = msk_u8.to(device, non_blocking=True)
                    img_u8, y, cm, cb = gpu_batch_augment(img_u8, msk_u8, target_lab_stats, is_train=True, out_size=img_size)
                    x = gpu_u8_to_fp16_norm_color(img_u8, cm, cb, dtype=torch.float16)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(x)
                    loss = crit(logits, y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()

            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
            ) as prof:
                for _ in range(steps):
                    try:
                        img_u8, msk_u8 = next(it)
                    except StopIteration:
                        it = iter(loader)
                        img_u8, msk_u8 = next(it)
                    opt.zero_grad(set_to_none=True)
                    if not use_neon:
                        x = img_u8.permute(0, 3, 1, 2).float().to(device) / 255.0
                        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
                        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
                        x = (x - mean) / std
                        y = msk_u8.long().to(device)
                    else:
                        img_u8 = img_u8.to(device, non_blocking=True)
                        msk_u8 = msk_u8.to(device, non_blocking=True)
                        img_u8, y, cm, cb = gpu_batch_augment(img_u8, msk_u8, target_lab_stats, is_train=True, out_size=img_size)
                        x = gpu_u8_to_fp16_norm_color(img_u8, cm, cb, dtype=torch.float16)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits = model(x)
                        loss = crit(logits, y)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
            torch.cuda.synchronize(device)
            wall_s = time.perf_counter() - t0
            ka = prof.key_averages()
            cuda_events = [
                e for e in ka if getattr(e, "device_type", None) == torch.profiler.DeviceType.CUDA
            ]
            if cuda_events:
                total_cuda_us = sum(
                    float(getattr(e, "self_device_time_total", 0.0) or getattr(e, "device_time_total", 0.0))
                    for e in cuda_events
                )
                memcpy_us = sum(
                    float(getattr(e, "self_device_time_total", 0.0) or getattr(e, "device_time_total", 0.0))
                    for e in cuda_events
                    if "Memcpy" in e.key or "memcpy" in e.key
                )
            else:
                total_cuda_us = sum(
                    float(getattr(e, "self_cuda_time_total", 0.0) or getattr(e, "cuda_time_total", 0.0))
                    for e in ka
                )
                memcpy_us = sum(
                    float(getattr(e, "self_cuda_time_total", 0.0) or getattr(e, "cuda_time_total", 0.0))
                    for e in ka
                    if "Memcpy" in e.key or "memcpy" in e.key
                )
            compute_us = max(0.0, total_cuda_us - memcpy_us)
            wall_ms_step = (wall_s / steps) * 1000.0
            cuda_ms_step = compute_us / (steps * 1000.0)
            h2d_ms_step = memcpy_us / (steps * 1000.0)
            host_gap_ms = max(0.0, wall_ms_step - cuda_ms_step - h2d_ms_step)
            results[mode] = {
                "batch_size_per_gpu": batch_size_per_gpu,
                "steps": steps,
                "wall_ms_per_step": round(wall_ms_step, 2),
                "cuda_compute_ms_per_step": round(cuda_ms_step, 2),
                "h2d_memcpy_ms_per_step": round(h2d_ms_step, 2),
                "host_idle_gap_ms_per_step": round(host_gap_ms, 2),
                "host_idle_pct": round(100.0 * host_gap_ms / max(wall_ms_step, 1e-3), 2),
                "images_per_sec_1gpu": round((batch_size_per_gpu * steps) / wall_s, 2),
                "est_images_per_sec_2gpu_ddp": round(1.88 * (batch_size_per_gpu * steps) / wall_s, 2),
                "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1),
            }
        finally:
            del loader, ds, model, opt, scaler, crit
            gc.collect()
            torch.cuda.empty_cache()
    return results


def train_ddp_job(
    train_recs: List[Dict],
    val_recs: List[Dict],
    target_lab_stats: Optional[Dict],
    out_dir: str,
    arch: str = "convnext_base",
    img_size: int = 512,
    epochs: int = 12,
    batch_size_per_gpu: int = 8,
    grad_accum_steps: int = 1,
    head_lr: float = 3.5e-4,
    backbone_lr: float = 8e-5,
    class_weights: Tuple[float, float, float, float] = (1.0, 2.8, 3.2, 1.15),
    ce_weight: float = 0.45,
    dice_weight: float = 0.55,
    num_workers: int = 2,
    max_steps_per_epoch: Optional[int] = None,
    two_stage: bool = True,
) -> Dict:
    """Run Two-Stage DDP FP16 AMP training with zero-CPU GPU augs, Triton loss, Lovasz Stage-2, and EMA."""
    rank, local_rank, world_size = setup_ddp()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)
    torch.backends.cudnn.benchmark = True

    train_ds = GroundCoverCloudDataset(train_recs, img_size=img_size, is_train=True, use_gpu_aug=True)
    val_ds = GroundCoverCloudDataset(val_recs, img_size=img_size, is_train=False, use_gpu_aug=True)

    # Stage 1 sampler: uniform over balanced/oversampled train_recs; Stage 2 sampler: domain + clean-taxonomy weighted
    stage1_epochs = max(1, int(round(epochs * 0.62))) if (two_stage and epochs >= 4) else epochs
    stage1_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    stage2_weights = make_stage2_domain_weights(train_recs)
    stage2_sampler = DistributedWeightedSampler(
        stage2_weights, num_replicas=world_size, rank=rank, num_samples_total=len(train_ds), seed=42
    )
    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None

    train_loader_s1 = DataLoader(
        train_ds,
        batch_size=batch_size_per_gpu,
        sampler=stage1_sampler,
        shuffle=(stage1_sampler is None),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=3 if num_workers > 0 else None,
    )
    train_loader_s2 = DataLoader(
        train_ds,
        batch_size=batch_size_per_gpu,
        sampler=stage2_sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=3 if num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size_per_gpu,
        sampler=val_sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    model = build_model(arch, num_classes=4, pretrained=True, img_size=img_size).to(device)
    model = model.to(memory_format=torch.channels_last)
    if world_size > 1:
        if batch_size_per_gpu < 4:
            model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=(arch == "dinov2_base_dpt"),
        )

    ema = ModelEMA(model, decay=0.995, device=device)
    if rank == 0:
        print("TRITON COMPILE INFO:", json.dumps(inspect_triton_compile_info(device)), flush=True)

    criterion = FusedWeightedCEGlobalDiceLoss(
        class_weights=class_weights,
        ce_weight=ce_weight,
        dice_weight=dice_weight,
        smooth=1e-4,
        use_ddp=(world_size > 1),
        tversky_alpha=(0.5, 0.45, 0.45, 0.5),
        tversky_beta=(0.5, 0.55, 0.55, 0.5),
    ).to(device)

    raw_model = model.module if hasattr(model, "module") else model
    param_groups = make_param_groups(raw_model, head_lr=head_lr, backbone_lr=backbone_lr, weight_decay=1e-2)
    optimizer = torch.optim.AdamW(param_groups, fused=torch.cuda.is_available())
    grad_accum_steps = max(1, int(grad_accum_steps))
    micro_steps_per_ep = min(len(train_loader_s1), max_steps_per_epoch) if max_steps_per_epoch else len(train_loader_s1)
    opt_steps_per_ep = max(1, (micro_steps_per_ep + grad_accum_steps - 1) // grad_accum_steps)
    total_steps = max(1, epochs * opt_steps_per_ep)
    warmup_steps = min(opt_steps_per_ep, max(20, int(0.06 * total_steps)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    best_dice = -1.0
    best_ckpt = os.path.join(out_dir, f"best_{arch}.pt")
    history: List[Dict] = []

    for ep in range(1, epochs + 1):
        in_stage2 = two_stage and (ep > stage1_epochs)
        active_loader = train_loader_s2 if in_stage2 else train_loader_s1
        if in_stage2:
            stage2_sampler.set_epoch(ep)
        elif stage1_sampler is not None:
            stage1_sampler.set_epoch(ep)

        model.train()
        ep_t0 = time.perf_counter()
        loss_acc = 0.0
        n_steps = 0
        eff_total_micro = min(len(active_loader), max_steps_per_epoch) if max_steps_per_epoch else len(active_loader)
        optimizer.zero_grad(set_to_none=True)

        for step_idx, (img_u8, msk_u8) in enumerate(active_loader):
            if max_steps_per_epoch and step_idx >= max_steps_per_epoch:
                break
            is_update_step = ((step_idx + 1) % grad_accum_steps == 0) or ((step_idx + 1) == eff_total_micro)
            img_u8 = img_u8.to(device, non_blocking=True)
            msk_u8 = msk_u8.to(device, non_blocking=True)
            img_u8, y_u8, c_mats, c_bias = gpu_batch_augment(
                img_u8,
                msk_u8,
                target_lab_stats=target_lab_stats,
                is_train=True,
                classmix_prob=(0.30 if in_stage2 else 0.42),
                out_size=img_size,
            )
            x = gpu_u8_to_fp16_norm_color(img_u8, c_mats, c_bias, dtype=torch.float16)

            sync_ctx = (
                model.no_sync()
                if (world_size > 1 and hasattr(model, "no_sync") and not is_update_step)
                else nullcontext()
            )
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(x)
                    base_loss = criterion(logits, y_u8)
                    if in_stage2:
                        probs_f = torch.softmax(logits.float(), dim=1)
                        lov_loss = lovasz_softmax_loss(probs_f, y_u8, ignore=255)
                        raw_loss = 0.45 * base_loss + 0.55 * lov_loss
                    else:
                        raw_loss = base_loss
                    scaled_loss = raw_loss / float(grad_accum_steps)
                scaler.scale(scaled_loss).backward()

            if is_update_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                ema.update(model)

            loss_acc += float(raw_loss.detach().item())
            n_steps += 1

        train_time = time.perf_counter() - ep_t0
        val_metrics = evaluate_validation(ema.ema, val_loader, device, world_size, img_size=img_size, rank=rank)

        if rank == 0:
            row = {
                "epoch": ep,
                "stage": 2 if in_stage2 else 1,
                "train_loss": round(loss_acc / max(1, n_steps), 4),
                "val_mean_dice": round(val_metrics["mean_dice"], 5),
                "val_per_class_dice": [round(x, 5) for x in val_metrics["per_class_dice"]],
                "epoch_train_sec": round(train_time, 1),
                "imgs_per_sec": round((n_steps * batch_size_per_gpu * world_size) / max(train_time, 1e-3), 1),
            }
            history.append(row)
            print(
                f"[{arch} S{row['stage']}] Ep {ep:02d}/{epochs:02d} | loss={row['train_loss']:.4f} | "
                f"val_mDice={row['val_mean_dice']:.5f} | cls={row['val_per_class_dice']} | "
                f"{row['imgs_per_sec']:.1f} img/s ({row['epoch_train_sec']:.1f}s)",
                flush=True,
            )
            if val_metrics["mean_dice"] > best_dice:
                best_dice = val_metrics["mean_dice"]
                save_state = {k: v.half().cpu() if v.dtype.is_floating_point else v.cpu() for k, v in ema.ema.state_dict().items()}
                torch.save({"arch": arch, "img_size": img_size, "state_dict": save_state, "val_metrics": row}, best_ckpt)

    if world_size > 1:
        dist.barrier()

    # Final single-GPU EMA OOF validation save on rank 0 (prioritizing clean-taxonomy OpenEarthMap + LandCover.ai + ISPRS val tiles!)
    if rank == 0 and os.path.exists(best_ckpt):
        ckpt = torch.load(best_ckpt, map_location=device)
        eval_net = build_model(arch, num_classes=4, pretrained=False, img_size=img_size).to(device)
        eval_net.load_state_dict(ckpt["state_dict"])
        eval_net = eval_net.half().to(memory_format=torch.channels_last)

        clean_val_recs = [r for r in val_recs if r.get("dataset") in ("openearthmap", "landcoverai", "isprs")]
        oof_val_ds = GroundCoverCloudDataset(clean_val_recs if len(clean_val_recs) >= 400 else val_recs, img_size=img_size, is_train=False, use_gpu_aug=True)
        single_val_loader = DataLoader(oof_val_ds, batch_size=batch_size_per_gpu, shuffle=False, num_workers=num_workers, pin_memory=True)
        oof_path = os.path.join(out_dir, f"oof_{arch}.npz")
        final_ema_val = evaluate_validation(eval_net, single_val_loader, device, world_size=1, img_size=img_size, save_oof_path=oof_path, rank=0)
        summary = {
            "arch": arch,
            "img_size": img_size,
            "n_train": len(train_recs),
            "n_val": len(val_recs),
            "n_clean_oof_val": len(oof_val_ds),
            "best_ckpt": best_ckpt,
            "ema_clean_val": final_ema_val,
            "history": history,
        }
        with open(os.path.join(out_dir, f"train_summary_{arch}.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    else:
        summary = {}

    cleanup_ddp(world_size)
    return summary
