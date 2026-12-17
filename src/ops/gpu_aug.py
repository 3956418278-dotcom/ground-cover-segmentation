"""Zero-CPU GPU batch augmentations for semantic segmentation on 2x Tesla T4."""

import math
from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F


def _parse_target_lab_stats(
    target_lab_stats: Optional[Union[Dict, Sequence]],
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Extract target OpenCV CIE-LAB (mean, std) without host-device sync."""
    default_mean = (78.2, 125.8, 131.6)
    default_std = (34.0, 2.7, 4.4)
    if target_lab_stats is None:
        return default_mean, default_std

    if isinstance(target_lab_stats, dict):
        mean = target_lab_stats.get("val_lab_mean")
        std = target_lab_stats.get("val_lab_std")
        samples = target_lab_stats.get("val_lab_samples")
        if mean is None and samples:
            n = len(samples)
            mean = [sum(float(s[0][c]) for s in samples) / n for c in range(3)]
        if std is None and samples:
            n = len(samples)
            std = [sum(float(s[1][c]) for s in samples) / n for c in range(3)]
        m_out = tuple(float(v) for v in mean[:3]) if mean is not None and len(mean) >= 3 else default_mean
        s_out = tuple(float(v) for v in std[:3]) if std is not None and len(std) >= 3 else default_std
        return m_out, s_out

    if isinstance(target_lab_stats, (list, tuple)) and len(target_lab_stats) > 0:
        first = target_lab_stats[0]
        if isinstance(first, (list, tuple)) and len(first) == 2 and isinstance(first[0], (list, tuple)):
            n = len(target_lab_stats)
            m_out = tuple(sum(float(s[0][c]) for s in target_lab_stats) / n for c in range(3))
            s_out = tuple(sum(float(s[1][c]) for s in target_lab_stats) / n for c in range(3))
            return m_out, s_out
        if len(target_lab_stats) >= 3 and isinstance(first, (int, float)):
            return tuple(float(v) for v in target_lab_stats[:3]), default_std

    return default_mean, default_std


def sample_color_affine_gpu(
    batch_size: int,
    device: torch.device,
    target_lab_stats: Optional[Union[Dict, Sequence]] = None,
    target_color_prob: float = 0.55,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample per-image 3x3 RGB color-jitter + target-domain desaturation/channel-shift affine on GPU."""
    lab_mean, lab_std = _parse_target_lab_stats(target_lab_stats)

    # Empirical OpenCV LAB offsets relative to neutral (a=128, b=128)
    d_a = (lab_mean[1] - 128.0) / 128.0
    d_b = (lab_mean[2] - 128.0) / 128.0
    l_ratio = max(0.50, min(1.10, lab_mean[0] / 120.0))
    chroma_std = math.hypot(lab_std[1], lab_std[2])
    sat_center = max(0.28, min(0.80, chroma_std / 12.5))

    use_tgt = torch.rand((batch_size,), device=device) < target_color_prob

    # Saturation: target branch matches low-saturation target aerial stats; general branch preserves invariance
    sat_lo_t = max(0.20, sat_center - 0.16)
    sat_hi_t = min(0.85, sat_center + 0.24)
    sat_tgt = sat_lo_t + (sat_hi_t - sat_lo_t) * torch.rand((batch_size,), device=device)
    sat_gen = 0.65 + 0.60 * torch.rand((batch_size,), device=device)
    sat = torch.where(use_tgt, sat_tgt, sat_gen)

    # Exposure & contrast
    exp_lo_t = max(0.55, l_ratio * 0.85)
    exp_hi_t = min(1.08, l_ratio * 1.45)
    exp_tgt = exp_lo_t + (exp_hi_t - exp_lo_t) * torch.rand((batch_size,), device=device)
    exp_gen = 0.85 + 0.30 * torch.rand((batch_size,), device=device)
    exp_gain = torch.where(use_tgt, exp_tgt, exp_gen)

    con_tgt = 0.82 + 0.33 * torch.rand((batch_size,), device=device)
    con_gen = 0.82 + 0.36 * torch.rand((batch_size,), device=device)
    con = torch.where(use_tgt, con_tgt, con_gen)

    # Per-channel RGB gain capturing target B/R warm-greenish chromatic balance
    tgt_rgb_gain = torch.tensor(
        [
            max(0.82, min(1.18, 1.0 + 0.60 * d_a + 0.45 * d_b)),
            max(0.82, min(1.18, 1.0 - 0.50 * d_a + 0.20 * d_b)),
            max(0.82, min(1.18, 1.0 - 1.25 * d_b)),
        ],
        dtype=torch.float32,
        device=device,
    ).view(1, 3)
    g_tgt = tgt_rgb_gain + (torch.rand((batch_size, 3), device=device) * 0.10 - 0.05)
    g_gen = 1.0 + (torch.rand((batch_size, 3), device=device) * 0.14 - 0.07)
    g = torch.where(use_tgt.view(batch_size, 1), g_tgt, g_gen)

    # Brightness shift (shared luminance bias + mild per-channel drift)
    b_tgt = (torch.rand((batch_size, 1), device=device) * 0.11 - 0.07) + (
        torch.rand((batch_size, 3), device=device) * 0.03 - 0.015
    )
    b_gen = (torch.rand((batch_size, 1), device=device) * 0.14 - 0.07) + (
        torch.rand((batch_size, 3), device=device) * 0.03 - 0.015
    )
    b_shift = torch.where(use_tgt.view(batch_size, 1), b_tgt, b_gen)

    # Compose M = diag(contrast * exposure * g) @ (sat * I + (1 - sat) * 1 * luma^T)
    luma = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32, device=device)
    eye = torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0)
    gray_mat = luma.view(1, 1, 3).expand(1, 3, 3)
    m_sat = sat.view(batch_size, 1, 1) * eye + (1.0 - sat).view(batch_size, 1, 1) * gray_mat

    row_scale = (con * exp_gain).view(batch_size, 1) * g
    color_mats = (m_sat * row_scale.view(batch_size, 3, 1)).contiguous()
    color_bias = (0.5 * (1.0 - con).view(batch_size, 1) + b_shift).contiguous()
    return color_mats, color_bias


@torch.no_grad()
def gpu_batch_augment(
    img_u8: torch.Tensor,
    msk_u8: torch.Tensor,
    target_lab_stats: Optional[Union[Dict, Sequence]] = None,
    is_train: bool = True,
    classmix_prob: float = 0.40,
    scale_prob: float = 0.70,
    scale_range: Tuple[float, float] = (0.82, 1.22),
    target_color_prob: float = 0.55,
    out_size: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-CPU GPU batch augmentation returning (img_u8, msk_u8, color_mats, color_bias).

    Steps during training:
      (a) Exact D4 dihedral flips/rot90 independently per image on GPU,
      (b) GPU Rare-Class (Buildings=1, Water=2) ClassMix across a batch derangement (p=0.40),
      (c) Random multi-scale crop/zoom (0.82x..1.22x) via float32 affine_grid/grid_sample
          with ignore_index=255 border masking,
      (d) Per-image 3x3 RGB color-jitter + target-domain desaturation/channel-shift affine
          matrices ready for fused gpu_u8_to_fp16_norm_color.
    """
    assert img_u8.ndim == 4 and img_u8.shape[-1] == 3, f"Expected img_u8 (B,H,W,3), got {img_u8.shape}"
    assert msk_u8.ndim == 3, f"Expected msk_u8 (B,H,W), got {msk_u8.shape}"

    B, H, W, _ = img_u8.shape
    device = img_u8.device
    out_h = int(out_size) if out_size is not None else H
    out_w = int(out_size) if out_size is not None else W

    if not is_train:
        if H != out_h or W != out_w:
            img_f = img_u8.permute(0, 3, 1, 2).float()
            img_u8 = (
                F.interpolate(img_f, size=(out_h, out_w), mode="bilinear", align_corners=False)
                .clamp_(0.0, 255.0)
                .round_()
                .to(torch.uint8)
                .permute(0, 2, 3, 1)
                .contiguous()
            )
            msk_u8 = (
                F.interpolate(msk_u8.unsqueeze(1).float(), size=(out_h, out_w), mode="nearest")
                .squeeze(1)
                .to(torch.uint8)
                .contiguous()
            )
        eye = torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0).expand(B, 3, 3).contiguous()
        zeros = torch.zeros((B, 3), dtype=torch.float32, device=device)
        return img_u8, msk_u8, eye, zeros

    # (a) Per-image D4 dihedral group via {identity, transpose} x {identity, hflip} x {identity, vflip}
    if H == W:
        do_t = torch.rand((B, 1, 1), device=device) < 0.5
        img_u8 = torch.where(do_t.unsqueeze(-1), img_u8.transpose(1, 2), img_u8)
        msk_u8 = torch.where(do_t, msk_u8.transpose(1, 2), msk_u8)

    do_hf = torch.rand((B, 1, 1), device=device) < 0.5
    img_u8 = torch.where(do_hf.unsqueeze(-1), img_u8.flip(2), img_u8)
    msk_u8 = torch.where(do_hf, msk_u8.flip(2), msk_u8)

    do_vf = torch.rand((B, 1, 1), device=device) < 0.5
    img_u8 = torch.where(do_vf.unsqueeze(-1), img_u8.flip(1), img_u8)
    msk_u8 = torch.where(do_vf, msk_u8.flip(1), msk_u8)

    # (b) GPU Rare-Class (Buildings=1, Water=2) ClassMix across a random batch derangement
    if B > 1 and classmix_prob > 0.0:
        shift = torch.randint(1, B, (B,), device=device)
        perm = (torch.arange(B, device=device) + shift) % B
        src_img = img_u8[perm]
        src_msk = msk_u8[perm]

        rare_donor = (src_msk == 1) | (src_msk == 2)
        rare_frac = rare_donor.float().mean(dim=(1, 2), keepdim=True)
        do_mix = torch.rand((B, 1, 1), device=device) < classmix_prob
        target_not_rare = (msk_u8 != 1) & (msk_u8 != 2)
        paste = do_mix & rare_donor & (rare_frac <= 0.55) & target_not_rare

        img_u8 = torch.where(paste.unsqueeze(-1), src_img, img_u8)
        msk_u8 = torch.where(paste, src_msk, msk_u8)

    # (c) Random multi-scale crop/zoom (0.82x..1.22x) + fused resize to (out_h, out_w)
    if scale_prob > 0.0 or H != out_h or W != out_w:
        s_lo, s_hi = float(scale_range[0]), float(scale_range[1])
        do_scale = torch.rand((B,), device=device) < scale_prob
        rand_scale = s_lo + (s_hi - s_lo) * torch.rand((B,), device=device)
        scale = torch.where(do_scale, rand_scale, torch.ones((B,), device=device))
        inv_s = 1.0 / scale
        max_t = (1.0 - inv_s).abs()
        tx = (torch.rand((B,), device=device) * 2.0 - 1.0) * max_t
        ty = (torch.rand((B,), device=device) * 2.0 - 1.0) * max_t

        theta = torch.zeros((B, 2, 3), dtype=torch.float32, device=device)
        theta[:, 0, 0] = inv_s
        theta[:, 1, 1] = inv_s
        theta[:, 0, 2] = tx
        theta[:, 1, 2] = ty

        grid = F.affine_grid(theta, size=(B, 3, out_h, out_w), align_corners=False)
        img_f = img_u8.permute(0, 3, 1, 2).float()
        img_out = F.grid_sample(img_f, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
        img_u8 = img_out.clamp_(0.0, 255.0).round_().to(torch.uint8).permute(0, 2, 3, 1).contiguous()

        msk_f = msk_u8.unsqueeze(1).float()
        msk_out = F.grid_sample(msk_f, grid, mode="nearest", padding_mode="border", align_corners=False)
        msk_u8 = msk_out.squeeze(1).round_().to(torch.uint8)
        oob = (grid[..., 0] < -1.0) | (grid[..., 0] > 1.0) | (grid[..., 1] < -1.0) | (grid[..., 1] > 1.0)
        msk_u8 = torch.where(oob, torch.full_like(msk_u8, 255), msk_u8).contiguous()
    else:
        img_u8 = img_u8.contiguous()
        msk_u8 = msk_u8.contiguous()

    # (d) Sample per-image 3x3 RGB color/desaturation affine for fused Triton norm kernel
    color_mats, color_bias = sample_color_affine_gpu(
        B,
        device=device,
        target_lab_stats=target_lab_stats,
        target_color_prob=target_color_prob,
    )
    return img_u8, msk_u8, color_mats, color_bias
