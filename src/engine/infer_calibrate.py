"""OOF global-Dice calibration, batched GPU 8-view D4 + multi-scale TTA inference, and visual audit."""

import itertools
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.models.architectures import build_model
from src.ops.fast_rle import rle_encode_binary_fast, rle_encode_multiclass_fast
from src.ops.triton_seg_ops import gpu_uint8_to_fp16_normalize


PALETTE_RGB = np.array([
    [190, 190, 190],  # 0: other
    [230,  40,  40],  # 1: buildings
    [ 35, 110, 235],  # 2: water
    [ 40, 185,  60],  # 3: trees
], dtype=np.uint8)


def global_dice_from_preds(preds: np.ndarray, targets: np.ndarray) -> Tuple[List[float], float]:
    valid = targets < 4
    p = preds[valid]
    t = targets[valid]
    dices = []
    for c in range(4):
        pc = p == c
        tc = t == c
        inter = float(np.sum(pc & tc))
        denom = float(np.sum(pc) + np.sum(tc))
        dices.append((2.0 * inter / denom) if denom > 0 else 1.0)
    return dices, float(np.mean(dices))


def postprocess_speckle_mask(cls_mask: np.ndarray, min_area_b: int = 0, min_area_w: int = 0) -> np.ndarray:
    """Remove tiny isolated false-positive speckles for rare classes while preserving true objects."""
    if min_area_b <= 0 and min_area_w <= 0:
        return cls_mask
    out = cls_mask.copy()
    for cls_id, min_a in ((1, min_area_b), (2, min_area_w)):
        if min_a <= 0:
            continue
        bmask = (out == cls_id).astype(np.uint8)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bmask, connectivity=8)
        if n_lbl <= 1:
            continue
        for lid in range(1, n_lbl):
            if int(stats[lid, cv2.CC_STAT_AREA]) < min_a:
                out[labels == lid] = 0
    return out


def _simplex_grid(n_models: int, step: float = 0.05, min_w: float = 0.10) -> List[List[float]]:
    if n_models == 1:
        return [[1.0]]
    ticks = int(round(1.0 / step))
    min_t = max(1, int(round(min_w / step)))
    out: List[List[float]] = []
    for combo in itertools.product(range(min_t, ticks + 1), repeat=n_models - 1):
        rem = ticks - sum(combo)
        if rem >= min_t:
            out.append([c * step for c in combo] + [rem * step])
    return out or [[1.0 / n_models] * n_models]


def calibrate_class_multipliers(probs_list: List[np.ndarray], targets: np.ndarray) -> Dict:
    """Simplex ensemble weight search + coordinate ascent on per-class multipliers for global macro-Dice."""
    n_models = len(probs_list)
    probs_f32 = [p.astype(np.float32) for p in probs_list]
    best_w = [1.0 / n_models] * n_models

    if 2 <= n_models <= 4:
        step = 0.05 if n_models <= 3 else 0.10
        best_blend_score = -1.0
        for cand_w in _simplex_grid(n_models, step=step, min_w=0.10):
            blend = np.zeros_like(probs_f32[0], dtype=np.float32)
            for w_i, pr in zip(cand_w, probs_f32):
                blend += w_i * pr
            _, sc = global_dice_from_preds(blend.argmax(axis=1), targets)
            if sc > best_blend_score:
                best_blend_score = sc
                best_w = [round(float(x), 4) for x in cand_w]

    probs = np.zeros_like(probs_f32[0], dtype=np.float32)
    for w, pr in zip(best_w, probs_f32):
        probs += w * pr

    raw_cls, raw_mean = global_dice_from_preds(probs.argmax(axis=1), targets)

    mult = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    best_score = raw_mean
    grid = np.linspace(0.40, 3.00, 40)
    for _ in range(4):
        for c in range(1, 4):
            cur = mult[c]
            for val in grid:
                trial = mult.copy()
                trial[c] = val
                pred = (probs * trial.reshape(1, 4, 1, 1)).argmax(axis=1)
                _, sc = global_dice_from_preds(pred, targets)
                if sc > best_score + 1e-5:
                    best_score = sc
                    cur = float(val)
            mult[c] = cur

    cal_preds = (probs * mult.reshape(1, 4, 1, 1)).argmax(axis=1).astype(np.uint8)
    cal_cls, cal_mean = global_dice_from_preds(cal_preds, targets)

    # Check whether tiny rare-class speckle removal improves OOF global Dice (OOF is 128x128 -> 16x area at 512x512)
    best_min_b_oof, best_min_w_oof = 0, 0
    best_post_mean = cal_mean
    for mb in (0, 2, 4):
        for mw in (0, 2, 4):
            if mb == 0 and mw == 0:
                continue
            pp = np.stack([postprocess_speckle_mask(cal_preds[i], mb, mw) for i in range(len(cal_preds))], axis=0)
            _, sc = global_dice_from_preds(pp, targets)
            if sc > best_post_mean + 2e-4:
                best_post_mean = sc
                best_min_b_oof, best_min_w_oof = mb, mw

    # Scale 128x128 OOF pixel area to 512x512 full-res area (x16)
    min_area_512 = {"buildings": int(best_min_b_oof * 16), "water": int(best_min_w_oof * 16)}

    # Also evaluate independent per-class binary thresholds
    valid = targets < 4
    bin_taus = []
    bin_cls_dices = []
    for c in range(4):
        pc_all = probs[:, c][valid]
        tc_all = (targets[valid] == c)
        best_tau, best_cd = 0.5, 0.0
        for tau in np.linspace(0.20, 0.70, 21):
            pred_c = pc_all > tau
            inter = float(np.sum(pred_c & tc_all))
            denom = float(np.sum(pred_c) + np.sum(tc_all))
            cd = (2.0 * inter / denom) if denom > 0 else 1.0
            if cd > best_cd:
                best_cd = cd
                best_tau = float(tau)
        bin_taus.append(round(best_tau, 4))
        bin_cls_dices.append(best_cd)

    return {
        "blend_weights": best_w,
        "raw_mean_dice": raw_mean,
        "raw_per_class": raw_cls,
        "multipliers": [round(float(x), 4) for x in mult.tolist()],
        "calibrated_argmax_mean_dice": cal_mean,
        "calibrated_argmax_per_class": cal_cls,
        "post_speckle_mean_dice": best_post_mean,
        "min_area_512": min_area_512,
        "binary_taus": bin_taus,
        "binary_mean_dice": float(np.mean(bin_cls_dices)),
        "binary_per_class": bin_cls_dices,
    }


def _build_d4_batch_u8(img_u8_hwc: torch.Tensor) -> torch.Tensor:
    """Create all 8 dihedral D4 views (8, H, W, 3) on GPU without CPU roundtrips."""
    r0 = img_u8_hwc
    r1 = torch.rot90(r0, 1, dims=(0, 1))
    r2 = torch.rot90(r0, 2, dims=(0, 1))
    r3 = torch.rot90(r0, 3, dims=(0, 1))
    f0 = torch.flip(r0, dims=(1,))
    f1 = torch.rot90(f0, 1, dims=(0, 1))
    f2 = torch.rot90(f0, 2, dims=(0, 1))
    f3 = torch.rot90(f0, 3, dims=(0, 1))
    return torch.stack([r0, r1, r2, r3, f0, f1, f2, f3], dim=0).contiguous()


def _invert_d4_probs_mean(probs_8chw: torch.Tensor) -> torch.Tensor:
    """Invert the 8 dihedral D4 views (8, C, H, W) on GPU and return averaged (1, C, H, W) probs."""
    p0 = probs_8chw[0]
    p1 = torch.rot90(probs_8chw[1], -1, dims=(1, 2))
    p2 = torch.rot90(probs_8chw[2], -2, dims=(1, 2))
    p3 = torch.rot90(probs_8chw[3], -3, dims=(1, 2))
    q0 = torch.flip(probs_8chw[4], dims=(2,))
    q1 = torch.flip(torch.rot90(probs_8chw[5], -1, dims=(1, 2)), dims=(2,))
    q2 = torch.flip(torch.rot90(probs_8chw[6], -2, dims=(1, 2)), dims=(2,))
    q3 = torch.flip(torch.rot90(probs_8chw[7], -3, dims=(1, 2)), dims=(2,))
    return ((p0 + p1 + p2 + p3 + q0 + q1 + q2 + q3) * 0.125).unsqueeze(0)


@torch.no_grad()
def predict_probs_tta_gpu(
    models: Sequence[Tuple[torch.nn.Module, int, float]],
    img_rgb: np.ndarray,
    device: torch.device,
    use_d4: bool = True,
    scales: Tuple[float, ...] = (1.0,),
) -> torch.Tensor:
    """Predict fused (4, orig_H, orig_W) float32 probability tensor on GPU using batched 8-view D4 + multi-scale TTA."""
    orig_h, orig_w = img_rgb.shape[:2]
    src_u8 = torch.from_numpy(np.ascontiguousarray(img_rgb)).to(device=device, non_blocking=True)
    src_f = src_u8.permute(2, 0, 1).unsqueeze(0).float()

    total_probs = torch.zeros((1, 4, orig_h, orig_w), dtype=torch.float32, device=device)
    total_weight = 0.0

    # Cache resized uint8 inputs by target resolution so multiple models at sz=512 share the resize + D4 stack
    d4_input_cache: Dict[int, torch.Tensor] = {}

    for model, base_sz, model_w in models:
        for sc in scales:
            sz = int(round(base_sz * sc))
            if base_sz % 14 == 0:
                sz = max(14, int(round(sz / 14.0)) * 14)
            else:
                sz = max(32, int(round(sz / 32.0)) * 32)

            x_norm = d4_input_cache.get(sz)
            if x_norm is None:
                if sz == orig_h and sz == orig_w:
                    rsz_u8 = src_u8
                else:
                    rsz_u8 = (
                        F.interpolate(src_f, size=(sz, sz), mode="bilinear", align_corners=False)[0]
                        .clamp_(0.0, 255.0)
                        .round_()
                        .to(torch.uint8)
                        .permute(1, 2, 0)
                        .contiguous()
                    )
                batch_u8 = _build_d4_batch_u8(rsz_u8) if use_d4 else rsz_u8.unsqueeze(0).contiguous()
                x_norm = gpu_uint8_to_fp16_normalize(batch_u8, dtype=torch.float16)
                d4_input_cache[sz] = x_norm

            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(x_norm)
            probs = torch.softmax(logits.float(), dim=1)
            avg_p = _invert_d4_probs_mean(probs) if use_d4 else probs
            if sz != orig_h or sz != orig_w:
                avg_p = F.interpolate(avg_p, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
            total_probs.add_(avg_p, alpha=float(model_w))
            total_weight += float(model_w)

    return (total_probs[0] / max(total_weight, 1e-6))


@torch.no_grad()
def predict_probs_tiled_1to1_gpu(
    models: Sequence[Tuple[torch.nn.Module, int, float]],
    img_rgb: np.ndarray,
    device: torch.device,
    use_d4: bool = True,
    small_scales: Tuple[float, ...] = (1.0, 1.22),
    tile_trigger: int = 720,
    tile_win: int = 560,
    global_weight: float = 0.28,
) -> torch.Tensor:
    """Native-GSD 1:1 overlapping sliding-window + global-context TTA for large mosaic images (>=720px)."""
    orig_h, orig_w = img_rgb.shape[:2]
    if max(orig_h, orig_w) < tile_trigger:
        return predict_probs_tta_gpu(models, img_rgb, device=device, use_d4=use_d4, scales=small_scales)

    p_global = predict_probs_tta_gpu(models, img_rgb, device=device, use_d4=use_d4, scales=(1.0,))
    win_h = min(tile_win, orig_h)
    win_w = min(tile_win, orig_w)
    overlap = 112

    ny = 1 if orig_h <= win_h else max(2, int(math.ceil((orig_h - overlap) / float(max(1, win_h - overlap)))))
    nx = 1 if orig_w <= win_w else max(2, int(math.ceil((orig_w - overlap) / float(max(1, win_w - overlap)))))
    ys = np.linspace(0, orig_h - win_h, ny).round().astype(int).tolist()
    xs = np.linspace(0, orig_w - win_w, nx).round().astype(int).tolist()

    wy = 0.15 + 0.85 * (torch.sin(torch.linspace(0.0, math.pi, win_h, device=device)) ** 2)
    wx = 0.15 + 0.85 * (torch.sin(torch.linspace(0.0, math.pi, win_w, device=device)) ** 2)
    w2d = (wy.unsqueeze(1) * wx.unsqueeze(0)).unsqueeze(0)

    acc_p = torch.zeros((4, orig_h, orig_w), dtype=torch.float32, device=device)
    acc_w = torch.zeros((1, orig_h, orig_w), dtype=torch.float32, device=device)
    for y0 in ys:
        for x0 in xs:
            crop = np.ascontiguousarray(img_rgb[y0:y0 + win_h, x0:x0 + win_w])
            p_crop = predict_probs_tta_gpu(models, crop, device=device, use_d4=use_d4, scales=(1.0,))
            acc_p[:, y0:y0 + win_h, x0:x0 + win_w].add_(p_crop * w2d)
            acc_w[:, y0:y0 + win_h, x0:x0 + win_w].add_(w2d)

    p_tiled = acc_p / acc_w.clamp(min=1e-6)
    return global_weight * p_global + (1.0 - global_weight) * p_tiled


@torch.no_grad()
def predict_probs_tta(
    models: Sequence[Tuple[torch.nn.Module, int, float]],
    img_rgb: np.ndarray,
    device: torch.device,
    use_d4: bool = True,
    scales: Tuple[float, ...] = (1.0,),
) -> np.ndarray:
    """Predict fused (4, orig_H, orig_W) float32 NumPy probability map via batched GPU TTA."""
    return predict_probs_tta_gpu(models, img_rgb, device=device, use_d4=use_d4, scales=scales).cpu().numpy()


def generate_submission_csv(
    test_dir: str,
    models: Sequence[Tuple[torch.nn.Module, int, float]],
    out_csv: str,
    device: torch.device,
    rle_order: str = "F",
    multipliers: Optional[Sequence[float]] = None,
    binary_taus: Optional[Sequence[float]] = None,
    use_d4: bool = True,
    scales: Tuple[float, ...] = (1.0,),
    min_area_b: int = 0,
    min_area_w: int = 0,
    stats_out_json: Optional[str] = None,
    out_csv_alt_order: Optional[str] = None,
) -> pd.DataFrame:
    """Generate Kaggle RLE submission CSV across all 946 test images and optionally record pixel ratios."""
    import json

    img_files = sorted(f for f in os.listdir(test_dir) if f.endswith(".png"))
    rows = []
    alt_rows = []
    alt_order = "C" if rle_order.upper() == "F" else "F"
    mult_gpu = (
        torch.tensor(multipliers, dtype=torch.float32, device=device).view(4, 1, 1)
        if multipliers is not None
        else None
    )
    pix_counts = np.zeros(4, dtype=np.int64)
    nonempty_cls = np.zeros(4, dtype=np.int64)

    for fn in img_files:
        stem = os.path.splitext(fn)[0]
        img_bgr = cv2.imread(os.path.join(test_dir, fn))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        probs_gpu = predict_probs_tta_gpu(models, img_rgb, device=device, use_d4=use_d4, scales=scales)

        if binary_taus is not None:
            probs = probs_gpu.cpu().numpy()
            for c in range(4):
                bmask = (probs[c] > binary_taus[c]).astype(np.uint8)
                cnt = int(bmask.sum())
                pix_counts[c] += cnt
                if cnt > 0:
                    nonempty_cls[c] += 1
                rle = rle_encode_binary_fast(bmask, order=rle_order)
                rows.append({"id": f"{stem}_{c}", "class": c, "predicted": rle})
                if out_csv_alt_order:
                    rle_alt = rle_encode_binary_fast(bmask, order=alt_order)
                    alt_rows.append({"id": f"{stem}_{c}", "class": c, "predicted": rle_alt})
        else:
            adj_gpu = probs_gpu * mult_gpu if mult_gpu is not None else probs_gpu
            cls_mask = adj_gpu.argmax(dim=0).to(torch.uint8).cpu().numpy()
            if min_area_b > 0 or min_area_w > 0:
                cls_mask = postprocess_speckle_mask(cls_mask, min_area_b=min_area_b, min_area_w=min_area_w)
            bc = np.bincount(cls_mask.ravel(), minlength=4)
            pix_counts += bc[:4]
            nonempty_cls += (bc[:4] > 0).astype(np.int64)
            rles = rle_encode_multiclass_fast(cls_mask, order=rle_order, num_classes=4)
            for c in range(4):
                rows.append({"id": f"{stem}_{c}", "class": c, "predicted": rles[c]})
            if out_csv_alt_order:
                rles_alt = rle_encode_multiclass_fast(cls_mask, order=alt_order, num_classes=4)
                for c in range(4):
                    alt_rows.append({"id": f"{stem}_{c}", "class": c, "predicted": rles_alt[c]})

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    if out_csv_alt_order and alt_rows:
        pd.DataFrame(alt_rows).to_csv(out_csv_alt_order, index=False)

    if stats_out_json:
        tot = max(1, int(pix_counts.sum()))
        audit = {
            "n_test_images": len(img_files),
            "rle_order": rle_order,
            "use_d4": use_d4,
            "scales": list(scales),
            "multipliers": list(multipliers) if multipliers is not None else [1.0, 1.0, 1.0, 1.0],
            "pixel_counts": [int(x) for x in pix_counts.tolist()],
            "pixel_fractions": [round(float(x) / tot, 6) for x in pix_counts.tolist()],
            "images_with_class_present": [int(x) for x in nonempty_cls.tolist()],
        }
        with open(stats_out_json, "w", encoding="utf-8") as f:
            json.dump(audit, f, indent=2)
    return df


def render_visual_audit(
    image_paths: List[str],
    models: Sequence[Tuple[torch.nn.Module, int, float]],
    out_png: str,
    device: torch.device,
    multipliers: Optional[Sequence[float]] = None,
    model_names: Optional[Sequence[str]] = None,
) -> None:
    """Save side-by-side visual audit grid: Pure Raw RGB | Individual Models | Calibrated Ensemble."""
    n = len(image_paths)
    cols = 1 + len(models) + (1 if len(models) > 1 else 0)
    fig, axes = plt.subplots(n, cols, figsize=(4.0 * cols, 3.6 * n))
    if n == 1:
        axes = axes[None, :]
    mult = np.asarray(multipliers, dtype=np.float32).reshape(4, 1, 1) if multipliers is not None else None

    for r, p in enumerate(image_paths):
        img_rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        tag = "VAL" if "VAL" in p else "TEST"
        axes[r, 0].imshow(img_rgb)
        axes[r, 0].set_title(f"[{tag}] {os.path.basename(p)} (Raw RGB)", fontsize=8.5)
        axes[r, 0].axis("off")

        ens = None
        for m_idx, (mdl, sz, w) in enumerate(models):
            pr = predict_probs_tta([(mdl, sz, 1.0)], img_rgb, device=device, use_d4=True, scales=(1.0,))
            ens = pr * w if ens is None else (ens + pr * w)
            vis = PALETTE_RGB[pr.argmax(axis=0)]
            m_title = model_names[m_idx] if (model_names and m_idx < len(model_names)) else f"Model {m_idx + 1}"
            axes[r, 1 + m_idx].imshow(vis)
            axes[r, 1 + m_idx].set_title(m_title, fontsize=8.5)
            axes[r, 1 + m_idx].axis("off")

        if len(models) > 1 and ens is not None:
            adj = ens * mult if mult is not None else ens
            vis_e = PALETTE_RGB[adj.argmax(axis=0)]
            axes[r, cols - 1].imshow(vis_e)
            axes[r, cols - 1].set_title("Calibrated Ensemble", fontsize=8.5)
            axes[r, cols - 1].axis("off")

    plt.tight_layout()
    plt.savefig(out_png, dpi=145, bbox_inches="tight")
    plt.close(fig)


def load_ckpt_model(ckpt_path: str, device: torch.device) -> Tuple[torch.nn.Module, int, str]:
    ckpt = torch.load(ckpt_path, map_location=device)
    arch = ckpt["arch"]
    img_size = int(ckpt["img_size"])
    model = build_model(arch, num_classes=4, pretrained=False, img_size=img_size).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model = model.half().to(memory_format=torch.channels_last).eval()
    return model, img_size, arch
