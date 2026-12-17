"""Round 3 Kaggle Cloud Kernel: 3-Family ensemble calibration, 72-view MS+D4 TTA, boundary-masked DACS UDA & visual audit."""

import argparse
import glob
import json
import os
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.datasets_cloud import (
    GroundCoverCloudDataset,
    compute_target_lab_stats,
    discover_input_mounts,
    prepare_contiguous_shards,
)
from src.engine.infer_calibrate import (
    calibrate_class_multipliers,
    generate_submission_csv,
    load_ckpt_model,
    predict_probs_tta_gpu,
    render_visual_audit,
)
from src.engine.train_ddp import ModelEMA, make_param_groups
from src.ops.gpu_aug import gpu_batch_augment
from src.ops.triton_seg_ops import (
    FusedWeightedCEGlobalDiceLoss,
    gpu_u8_to_fp16_norm_color,
    lovasz_softmax_loss,
)


class TargetPseudoDataset(Dataset):
    """High-confidence target-domain pseudo-labeled tiles with 3px boundary ignore_index=255."""

    def __init__(self, target_pairs: List[Tuple[np.ndarray, np.ndarray]], crop_size: int = 512):
        self.target_pairs = target_pairs
        self.crop_size = int(crop_size)

    def __len__(self) -> int:
        return len(self.target_pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img, mask = self.target_pairs[idx]
        if img.shape[0] != self.crop_size or img.shape[1] != self.crop_size:
            img = cv2.resize(img, (self.crop_size, self.crop_size), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (self.crop_size, self.crop_size), interpolation=cv2.INTER_NEAREST)
        return torch.from_numpy(np.ascontiguousarray(img)), torch.from_numpy(np.ascontiguousarray(mask))


def find_attached_artifacts(input_root: str = "/kaggle/input") -> Dict[str, Dict[str, str]]:
    found: Dict[str, Dict[str, str]] = {"ckpts": {}, "oofs": {}}
    for root, _, files in os.walk(input_root):
        for fn in sorted(files):
            p = os.path.join(root, fn)
            if fn.startswith("best_") and fn.endswith(".pt"):
                arch = fn[len("best_"):-3]
                found["ckpts"][arch] = p
            elif fn.startswith("oof_") and fn.endswith(".npz"):
                arch = fn[len("oof_"):-4]
                found["oofs"][arch] = p
    return found


def build_consensus_pseudo_pairs(
    val_dir: str,
    models: Sequence[Tuple[torch.nn.Module, int, float]],
    multipliers: Sequence[float],
    device: torch.device,
    conf_thresh: float = 0.90,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], Dict]:
    """Generate multi-teacher consensus pseudo-labels on real target VAL images with 3px boundary ignore ring."""
    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    val_paths = sorted(glob.glob(os.path.join(val_dir, "*.png")))
    mult_gpu = torch.tensor(multipliers, dtype=torch.float32, device=device).view(4, 1, 1)
    k3 = np.ones((3, 3), dtype=np.uint8)
    kept_fracs = []
    cls_counts = np.zeros(4, dtype=np.int64)

    for p in val_paths:
        img_rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        probs_gpu = predict_probs_tta_gpu(models, img_rgb, device=device, use_d4=True, scales=(0.875, 1.0, 1.25))
        max_raw_p = probs_gpu.max(dim=0).values.cpu().numpy()
        pred = (probs_gpu * mult_gpu).argmax(dim=0).to(torch.uint8).cpu().numpy()

        # Mask out 3px morphological boundary transition ring so blurry teacher edges are never reinforced
        dil = cv2.dilate(pred, k3, iterations=1)
        ero = cv2.erode(pred, k3, iterations=1)
        not_boundary = (dil == ero)

        keep = not_boundary & (
            (max_raw_p >= conf_thresh) | (((pred == 1) | (pred == 2)) & (max_raw_p >= 0.78))
        )
        pseudo = np.where(keep, pred, 255).astype(np.uint8)
        kept_fracs.append(float(keep.mean()))
        bc = np.bincount(pred.ravel(), minlength=4)
        cls_counts += bc[:4]
        pairs.append((img_rgb, pseudo))

    tot = max(1, int(cls_counts.sum()))
    pseudo_stats = {
        "n_val_images": len(val_paths),
        "mean_kept_pixel_fraction": round(float(np.mean(kept_fracs)) if kept_fracs else 0.0, 4),
        "val_pred_pixel_fractions": [round(float(x) / tot, 6) for x in cls_counts.tolist()],
    }
    return pairs, pseudo_stats


def uda_dacs_refine(
    ckpt_path: str,
    target_pairs: List[Tuple[np.ndarray, np.ndarray]],
    clean_source_recs: List[Dict],
    target_lab_stats: Dict,
    device: torch.device,
    epochs: int = 5,
    batch_size: int = 10,
) -> Tuple[torch.nn.Module, int, str]:
    """Fine-tune teacher checkpoint on mixed target consensus pseudo-labels + clean rare-class source tiles with GPU ClassMix."""
    model, sz, arch = load_ckpt_model(ckpt_path, device)
    model = model.float().to(memory_format=torch.channels_last).train()
    ema = ModelEMA(model, decay=0.992, device=device)

    ds_tgt = TargetPseudoDataset(target_pairs, crop_size=512)
    # Pair 4x target pseudo tiles (~400) with 600 clean rare-class source tiles so every batch mixes real target & crisp rare objects
    rare_src = [r for r in clean_source_recs if (r.get("has_b") or r.get("has_w"))][:600]
    ds_src = GroundCoverCloudDataset(rare_src, img_size=sz, is_train=True, use_gpu_aug=True)
    combined = torch.utils.data.ConcatDataset([ds_tgt, ds_tgt, ds_tgt, ds_tgt, ds_src])
    loader = DataLoader(combined, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)

    crit = FusedWeightedCEGlobalDiceLoss(
        class_weights=(1.0, 2.6, 3.0, 1.15),
        ce_weight=0.45,
        dice_weight=0.55,
        use_ddp=False,
        tversky_alpha=(0.5, 0.45, 0.45, 0.5),
        tversky_beta=(0.5, 0.55, 0.55, 0.5),
    ).to(device)
    opt = torch.optim.AdamW(
        make_param_groups(model, head_lr=7e-5, backbone_lr=1.5e-5, weight_decay=1e-2),
        fused=True,
    )
    scaler = torch.amp.GradScaler("cuda")

    for ep in range(1, epochs + 1):
        loss_acc, steps = 0.0, 0
        for img_u8, msk_u8 in loader:
            img_u8 = img_u8.to(device, non_blocking=True)
            msk_u8 = msk_u8.to(device, non_blocking=True)
            img_u8, y_u8, c_mats, c_bias = gpu_batch_augment(
                img_u8,
                msk_u8,
                target_lab_stats=target_lab_stats,
                is_train=True,
                classmix_prob=0.45,
                target_color_prob=0.35,
                out_size=sz,
            )
            x = gpu_u8_to_fp16_norm_color(img_u8, c_mats, c_bias, dtype=torch.float16)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(x)
                base_l = crit(logits, y_u8)
                lov_l = lovasz_softmax_loss(torch.softmax(logits.float(), dim=1), y_u8, ignore=255)
                loss = 0.45 * base_l + 0.55 * lov_l
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            ema.update(model)
            loss_acc += float(loss.detach().item())
            steps += 1
        print(f"[UDA-DACS {arch}] Ep {ep}/{epochs} | loss={loss_acc / max(1, steps):.4f}", flush=True)

    refined = ema.ema.to(device).half().to(memory_format=torch.channels_last).eval()
    return refined, sz, arch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rle-order", type=str, default="F")
    args = parser.parse_args()

    out_dir = "/kaggle/working"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda:0")

    mounts = discover_input_mounts("/kaggle/input")
    target_stats = compute_target_lab_stats(mounts["val_dir"], mounts["test_dir"])
    arts = find_attached_artifacts("/kaggle/input")
    print("FOUND ARTIFACTS:", json.dumps(arts, indent=2), flush=True)
    assert len(arts["ckpts"]) >= 1, "No trained checkpoints found in /kaggle/input!"

    # 1. Calibrate simplex blend weights + per-class multipliers on clean-taxonomy OOF validation
    arches = sorted(arts["ckpts"].keys())
    blend_weights = [1.0 / len(arches)] * len(arches)
    multipliers = [1.0, 1.0, 1.0, 1.0]
    min_b, min_w = 0, 0
    binary_taus = None

    oof_list = []
    oof_arches = []
    targets_ref = None
    for a in arches:
        if a in arts["oofs"]:
            npz = np.load(arts["oofs"][a])
            if targets_ref is None or npz["targets"].shape == targets_ref.shape:
                oof_list.append(npz["probs"])
                oof_arches.append(a)
                if targets_ref is None:
                    targets_ref = npz["targets"]

    if len(oof_list) == len(arches) and targets_ref is not None:
        cal_info = calibrate_class_multipliers(oof_list, targets_ref)
        cal_info["arches"] = arches
        blend_weights = cal_info["blend_weights"]
        multipliers = cal_info["multipliers"]
        min_b = cal_info.get("min_area_512", {}).get("buildings", 0)
        min_w = cal_info.get("min_area_512", {}).get("water", 0)
        if cal_info["binary_mean_dice"] > cal_info["calibrated_argmax_mean_dice"] + 0.005:
            binary_taus = cal_info["binary_taus"]
        with open(os.path.join(out_dir, "ensemble_calibration.json"), "w", encoding="utf-8") as f:
            json.dump(cal_info, f, indent=2)
        print("ENSEMBLE CALIBRATION:", json.dumps(cal_info, indent=2), flush=True)

    # 2. Load orthogonal teacher models & emit 72-view Multi-Scale (0.875, 1.0, 1.25) x 8-D4 Supervised Ensemble
    sup_models = []
    for a, w in zip(arches, blend_weights):
        mdl, sz, _ = load_ckpt_model(arts["ckpts"][a], device)
        sup_models.append((mdl, sz, w))

    tta_scales = (0.875, 1.0, 1.25)
    sub_sup = os.path.join(out_dir, "sub_r3_sup_ens.csv")
    generate_submission_csv(
        mounts["test_dir"],
        sup_models,
        sub_sup,
        device=device,
        rle_order=args.rle_order,
        multipliers=multipliers,
        use_d4=True,
        scales=tta_scales,
        min_area_b=min_b,
        min_area_w=min_w,
        stats_out_json=os.path.join(out_dir, "test_pred_stats_sup_ens.json"),
    )
    print(f"Saved pure supervised 72-view calibrated ensemble -> {sub_sup}", flush=True)

    if binary_taus is not None:
        sub_bin = os.path.join(out_dir, "sub_r3_binary_tau.csv")
        generate_submission_csv(
            mounts["test_dir"],
            sup_models,
            sub_bin,
            device=device,
            rle_order=args.rle_order,
            binary_taus=binary_taus,
            use_d4=True,
            scales=tta_scales,
        )
        print(f"Saved binary-tau ensemble -> {sub_bin}", flush=True)

    # 3. Visual Audit on 8 real VAL + 8 real TEST images
    val_paths = sorted(glob.glob(os.path.join(mounts["val_dir"], "*.png")))[:8]
    test_paths = sorted(glob.glob(os.path.join(mounts["test_dir"], "*.png")))[:8]
    render_visual_audit(
        val_paths + test_paths,
        sup_models,
        os.path.join(out_dir, "val_and_test_visual_audit.png"),
        device,
        multipliers=multipliers,
        model_names=arches,
    )

    # 4. Target-Domain Consensus Boundary-Masked DACS Self-Training + Teacher-Student Convex Ensemble
    train_recs, _, _ = prepare_contiguous_shards(
        mounts, shard_dir="/tmp/gc_shards", val_ratio=0.065, seed=42, max_workers=4, target_lab_stats=target_stats
    )
    clean_source_recs = [r for r in train_recs if r.get("dataset") in ("openearthmap", "landcoverai", "isprs")]
    target_pairs, pseudo_stats = build_consensus_pseudo_pairs(
        mounts["val_dir"], sup_models, multipliers, device=device, conf_thresh=0.90
    )
    print("PSEUDO STATS:", json.dumps(pseudo_stats, indent=2), flush=True)

    student_models = []
    student_arches = [a for a in arches if a in ("convnext_base", "swin_base")] or arches[:1]
    for a in student_arches:
        ref_mdl, sz, _ = uda_dacs_refine(
            arts["ckpts"][a], target_pairs, clean_source_recs, target_stats, device, epochs=5, batch_size=10
        )
        student_models.append((ref_mdl, sz, 0.35 / len(student_arches)))

    # Convex blend: 0.65 * Supervised 3-Family Teachers + 0.35 * Target-Adapted DACS Students
    hybrid_models = [(m, sz, w * 0.65) for (m, sz, w) in sup_models] + student_models
    sub_uda = os.path.join(out_dir, "sub_r3_uda_ens.csv")
    generate_submission_csv(
        mounts["test_dir"],
        hybrid_models,
        sub_uda,
        device=device,
        rle_order=args.rle_order,
        multipliers=multipliers,
        use_d4=True,
        scales=tta_scales,
        min_area_b=min_b,
        min_area_w=min_w,
        stats_out_json=os.path.join(out_dir, "test_pred_stats_uda_ens.json"),
    )
    with open(os.path.join(out_dir, "target_pred_audit.json"), "w", encoding="utf-8") as f:
        json.dump({
            "pseudo_val_stats": pseudo_stats,
            "sup_test_stats": json.load(open(os.path.join(out_dir, "test_pred_stats_sup_ens.json"), encoding="utf-8")),
            "uda_test_stats": json.load(open(os.path.join(out_dir, "test_pred_stats_uda_ens.json"), encoding="utf-8")),
        }, f, indent=2)
    print(f"Saved teacher+DACS-student hybrid ensemble -> {sub_uda}", flush=True)


if __name__ == "__main__":
    main()
