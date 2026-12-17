"""Custom Triton operators and vectorized GPU losses for T4 (sm_75) semantic segmentation."""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


_IDENTITY_COLOR_CACHE: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_identity_color_params(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return cached (1, 3, 3) identity matrix and (1, 3) zero bias on device without per-step allocs."""
    cached = _IDENTITY_COLOR_CACHE.get(device)
    if cached is None:
        eye = torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0).contiguous()
        zeros = torch.zeros((1, 3), dtype=torch.float32, device=device).contiguous()
        cached = (eye, zeros)
        _IDENTITY_COLOR_CACHE[device] = cached
    return cached


if HAS_TRITON:
    @triton.jit
    def _u8_nhwc_to_fp16_cl_norm_color_kernel(
        img_ptr,
        color_mats_ptr,
        color_bias_ptr,
        out_ptr,
        hw,
        mat_stride_b,
        bias_stride_b,
        mean0: tl.constexpr,
        mean1: tl.constexpr,
        mean2: tl.constexpr,
        inv_std0: tl.constexpr,
        inv_std1: tl.constexpr,
        inv_std2: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """Fused uint8 NHWC -> FP16 channels_last with per-image 3x3 RGB affine + ImageNet norm."""
        pid_p = tl.program_id(0)
        pid_b = tl.program_id(1)

        offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        mask = offs < hw

        # Uniform per-image 3x3 matrix and 3-element bias loads (once per CTA)
        m_base = pid_b * mat_stride_b
        m00 = tl.load(color_mats_ptr + m_base + 0).to(tl.float32)
        m01 = tl.load(color_mats_ptr + m_base + 1).to(tl.float32)
        m02 = tl.load(color_mats_ptr + m_base + 2).to(tl.float32)
        m10 = tl.load(color_mats_ptr + m_base + 3).to(tl.float32)
        m11 = tl.load(color_mats_ptr + m_base + 4).to(tl.float32)
        m12 = tl.load(color_mats_ptr + m_base + 5).to(tl.float32)
        m20 = tl.load(color_mats_ptr + m_base + 6).to(tl.float32)
        m21 = tl.load(color_mats_ptr + m_base + 7).to(tl.float32)
        m22 = tl.load(color_mats_ptr + m_base + 8).to(tl.float32)

        b_base = pid_b * bias_stride_b
        b0 = tl.load(color_bias_ptr + b_base + 0).to(tl.float32)
        b1 = tl.load(color_bias_ptr + b_base + 1).to(tl.float32)
        b2 = tl.load(color_bias_ptr + b_base + 2).to(tl.float32)

        img_batch_off = pid_b.to(tl.int64) * hw * 3
        base = img_batch_off + offs.to(tl.int64) * 3

        inv_255 = 1.0 / 255.0
        r = tl.load(img_ptr + base + 0, mask=mask, other=0).to(tl.float32) * inv_255
        g = tl.load(img_ptr + base + 1, mask=mask, other=0).to(tl.float32) * inv_255
        b = tl.load(img_ptr + base + 2, mask=mask, other=0).to(tl.float32) * inv_255

        # Per-image 3x3 RGB affine color/desaturation transfer + sensor [0, 1] clamp
        rc = tl.minimum(tl.maximum(m00 * r + m01 * g + m02 * b + b0, 0.0), 1.0)
        gc = tl.minimum(tl.maximum(m10 * r + m11 * g + m12 * b + b1, 0.0), 1.0)
        bc = tl.minimum(tl.maximum(m20 * r + m21 * g + m22 * b + b2, 0.0), 1.0)

        # Fused ImageNet normalization and cast directly to channels_last output dtype
        ro = ((rc - mean0) * inv_std0).to(out_ptr.dtype.element_ty)
        go = ((gc - mean1) * inv_std1).to(out_ptr.dtype.element_ty)
        bo = ((bc - mean2) * inv_std2).to(out_ptr.dtype.element_ty)

        tl.store(out_ptr + base + 0, ro, mask=mask)
        tl.store(out_ptr + base + 1, go, mask=mask)
        tl.store(out_ptr + base + 2, bo, mask=mask)

    @triton.jit
    def _fused_ce_dice_fwd_kernel(
        logits_ptr,
        targets_ptr,
        weights_ptr,
        alpha_ptr,
        beta_ptr,
        lse_ptr,
        stats_ptr,
        n_pix,
        gamma: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """Compute block-summed weighted focal/CE, soft-Tversky/Dice stats, and save fp32 LSE."""
        pid = tl.program_id(0)
        offs = pid * BLOCK_P + tl.arange(0, BLOCK_P)
        mask = offs < n_pix

        base = offs.to(tl.int64) * 4
        z0 = tl.load(logits_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        z1 = tl.load(logits_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        z2 = tl.load(logits_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        z3 = tl.load(logits_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)

        y = tl.load(targets_ptr + offs, mask=mask, other=255).to(tl.int32)
        valid = mask & (y >= 0) & (y < 4)

        w0 = tl.load(weights_ptr + 0).to(tl.float32)
        w1 = tl.load(weights_ptr + 1).to(tl.float32)
        w2 = tl.load(weights_ptr + 2).to(tl.float32)
        w3 = tl.load(weights_ptr + 3).to(tl.float32)

        a0 = tl.load(alpha_ptr + 0).to(tl.float32)
        a1 = tl.load(alpha_ptr + 1).to(tl.float32)
        a2 = tl.load(alpha_ptr + 2).to(tl.float32)
        a3 = tl.load(alpha_ptr + 3).to(tl.float32)

        b0 = tl.load(beta_ptr + 0).to(tl.float32)
        b1 = tl.load(beta_ptr + 1).to(tl.float32)
        b2 = tl.load(beta_ptr + 2).to(tl.float32)
        b3 = tl.load(beta_ptr + 3).to(tl.float32)

        # Stable 4-way log-sum-exp in fp32, saved for fast backward
        m = tl.maximum(tl.maximum(z0, z1), tl.maximum(z2, z3))
        e0 = tl.exp(z0 - m)
        e1 = tl.exp(z1 - m)
        e2 = tl.exp(z2 - m)
        e3 = tl.exp(z3 - m)
        s = e0 + e1 + e2 + e3
        lse = m + tl.log(s)
        tl.store(lse_ptr + offs, lse, mask=mask)

        inv_s = 1.0 / s
        p0 = e0 * inv_s
        p1 = e1 * inv_s
        p2 = e2 * inv_s
        p3 = e3 * inv_s

        t0 = (y == 0).to(tl.float32)
        t1 = (y == 1).to(tl.float32)
        t2 = (y == 2).to(tl.float32)
        t3 = (y == 3).to(tl.float32)
        vf = valid.to(tl.float32)

        # Target logit, probability, and class weight
        z_t = z0 * t0 + z1 * t1 + z2 * t2 + z3 * t3
        p_t = p0 * t0 + p1 * t1 + p2 * t2 + p3 * t3
        w_t = w0 * t0 + w1 * t1 + w2 * t2 + w3 * t3

        neg_log_pt = tl.maximum(lse - z_t, 0.0)
        ce_pix = w_t * neg_log_pt
        if gamma > 0.0:
            one_minus_pt = tl.maximum(1.0 - p_t, 1e-6)
            mod = tl.exp(gamma * tl.log(one_minus_pt))
            ce_pix = ce_pix * mod
        ce_pix = tl.where(valid, ce_pix, 0.0)

        ce_blk = tl.sum(ce_pix, axis=0)
        vcnt_blk = tl.sum(vf, axis=0)

        pt0 = p0 * t0
        pt1 = p1 * t1
        pt2 = p2 * t2
        pt3 = p3 * t3

        i0 = tl.sum(pt0 * vf, axis=0)
        i1 = tl.sum(pt1 * vf, axis=0)
        i2 = tl.sum(pt2 * vf, axis=0)
        i3 = tl.sum(pt3 * vf, axis=0)

        # Scaled Tversky denominator: 2 * (TP + alpha * FP + beta * FN)
        # = 2 * ((1 - alpha - beta) * TP + alpha * P + beta * T)
        # Exact Soft-Dice (P + T) when alpha = beta = 0.5
        c0_tp = 2.0 * (1.0 - a0 - b0)
        c1_tp = 2.0 * (1.0 - a1 - b1)
        c2_tp = 2.0 * (1.0 - a2 - b2)
        c3_tp = 2.0 * (1.0 - a3 - b3)

        d0 = tl.sum((c0_tp * pt0 + 2.0 * a0 * p0 + 2.0 * b0 * t0) * vf, axis=0)
        d1 = tl.sum((c1_tp * pt1 + 2.0 * a1 * p1 + 2.0 * b1 * t1) * vf, axis=0)
        d2 = tl.sum((c2_tp * pt2 + 2.0 * a2 * p2 + 2.0 * b2 * t2) * vf, axis=0)
        d3 = tl.sum((c3_tp * pt3 + 2.0 * a3 * p3 + 2.0 * b3 * t3) * vf, axis=0)

        tl.atomic_add(stats_ptr + 0, ce_blk)
        tl.atomic_add(stats_ptr + 1, vcnt_blk)
        tl.atomic_add(stats_ptr + 2, i0)
        tl.atomic_add(stats_ptr + 3, i1)
        tl.atomic_add(stats_ptr + 4, i2)
        tl.atomic_add(stats_ptr + 5, i3)
        tl.atomic_add(stats_ptr + 6, d0)
        tl.atomic_add(stats_ptr + 7, d1)
        tl.atomic_add(stats_ptr + 8, d2)
        tl.atomic_add(stats_ptr + 9, d3)

    @triton.jit
    def _fused_ce_dice_bwd_kernel(
        logits_ptr,
        targets_ptr,
        weights_ptr,
        alpha_ptr,
        beta_ptr,
        lse_ptr,
        stats_ptr,
        grad_out_ptr,
        grad_logits_ptr,
        n_pix,
        ce_weight: tl.constexpr,
        dice_weight: tl.constexpr,
        smooth: tl.constexpr,
        world_scale: tl.constexpr,
        gamma: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """Analytic gradient for fused weighted focal/CE + DDP-global soft-Tversky/Dice using saved LSE."""
        pid = tl.program_id(0)
        offs = pid * BLOCK_P + tl.arange(0, BLOCK_P)
        mask = offs < n_pix

        base = offs.to(tl.int64) * 4
        z0 = tl.load(logits_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        z1 = tl.load(logits_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        z2 = tl.load(logits_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        z3 = tl.load(logits_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)

        y = tl.load(targets_ptr + offs, mask=mask, other=255).to(tl.int32)
        valid = mask & (y >= 0) & (y < 4)

        lse = tl.load(lse_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        w0 = tl.load(weights_ptr + 0).to(tl.float32)
        w1 = tl.load(weights_ptr + 1).to(tl.float32)
        w2 = tl.load(weights_ptr + 2).to(tl.float32)
        w3 = tl.load(weights_ptr + 3).to(tl.float32)

        a0 = tl.load(alpha_ptr + 0).to(tl.float32)
        a1 = tl.load(alpha_ptr + 1).to(tl.float32)
        a2 = tl.load(alpha_ptr + 2).to(tl.float32)
        a3 = tl.load(alpha_ptr + 3).to(tl.float32)

        b0 = tl.load(beta_ptr + 0).to(tl.float32)
        b1 = tl.load(beta_ptr + 1).to(tl.float32)
        b2 = tl.load(beta_ptr + 2).to(tl.float32)
        b3 = tl.load(beta_ptr + 3).to(tl.float32)

        g_out = tl.load(grad_out_ptr).to(tl.float32) * world_scale
        vcnt = tl.maximum(tl.load(stats_ptr + 1).to(tl.float32), 1.0)

        i0 = tl.load(stats_ptr + 2).to(tl.float32)
        i1 = tl.load(stats_ptr + 3).to(tl.float32)
        i2 = tl.load(stats_ptr + 4).to(tl.float32)
        i3 = tl.load(stats_ptr + 5).to(tl.float32)

        d0 = tl.load(stats_ptr + 6).to(tl.float32) + smooth
        d1 = tl.load(stats_ptr + 7).to(tl.float32) + smooth
        d2 = tl.load(stats_ptr + 8).to(tl.float32) + smooth
        d3 = tl.load(stats_ptr + 9).to(tl.float32) + smooth

        num0 = 2.0 * i0 + smooth
        num1 = 2.0 * i1 + smooth
        num2 = 2.0 * i2 + smooth
        num3 = 2.0 * i3 + smooth

        # Reconstruct probabilities directly from saved LSE (no max/sum/log recomputation)
        p0 = tl.exp(z0 - lse)
        p1 = tl.exp(z1 - lse)
        p2 = tl.exp(z2 - lse)
        p3 = tl.exp(z3 - lse)

        t0 = (y == 0).to(tl.float32)
        t1 = (y == 1).to(tl.float32)
        t2 = (y == 2).to(tl.float32)
        t3 = (y == 3).to(tl.float32)

        w_t = w0 * t0 + w1 * t1 + w2 * t2 + w3 * t3
        ce_scale = g_out * ce_weight / vcnt * w_t
        if gamma > 0.0:
            z_t = z0 * t0 + z1 * t1 + z2 * t2 + z3 * t3
            p_t = p0 * t0 + p1 * t1 + p2 * t2 + p3 * t3
            raw_ompt = 1.0 - p_t
            one_minus_pt = tl.maximum(raw_ompt, 1e-6)
            mod = tl.exp(gamma * tl.log(one_minus_pt))
            neg_log_pt = tl.maximum(lse - z_t, 0.0)
            d_mod = tl.where(raw_ompt > 1e-6, gamma * p_t * (mod / one_minus_pt) * neg_log_pt, 0.0)
            ce_scale = ce_scale * (mod + d_mod)

        # dD_c / dp_c = 2 * ((1 - alpha_c - beta_c) * t_c + alpha_c)
        dd0 = 2.0 * ((1.0 - a0 - b0) * t0 + a0)
        dd1 = 2.0 * ((1.0 - a1 - b1) * t1 + a1)
        dd2 = 2.0 * ((1.0 - a2 - b2) * t2 + a2)
        dd3 = 2.0 * ((1.0 - a3 - b3) * t3 + a3)

        # dL_tversky / dp_c = -dice_weight/4 * (2*t_c*D_c - N_c*(dD_c/dp_c)) / D_c^2
        d_scale = -g_out * dice_weight * 0.25
        gp0 = d_scale * (2.0 * t0 * d0 - num0 * dd0) / (d0 * d0)
        gp1 = d_scale * (2.0 * t1 * d1 - num1 * dd1) / (d1 * d1)
        gp2 = d_scale * (2.0 * t2 * d2 - num2 * dd2) / (d2 * d2)
        gp3 = d_scale * (2.0 * t3 * d3 - num3 * dd3) / (d3 * d3)

        dot_pg = p0 * gp0 + p1 * gp1 + p2 * gp2 + p3 * gp3

        gz0 = ce_scale * (p0 - t0) + p0 * (gp0 - dot_pg)
        gz1 = ce_scale * (p1 - t1) + p1 * (gp1 - dot_pg)
        gz2 = ce_scale * (p2 - t2) + p2 * (gp2 - dot_pg)
        gz3 = ce_scale * (p3 - t3) + p3 * (gp3 - dot_pg)

        gz0 = tl.where(valid, gz0, 0.0).to(grad_logits_ptr.dtype.element_ty)
        gz1 = tl.where(valid, gz1, 0.0).to(grad_logits_ptr.dtype.element_ty)
        gz2 = tl.where(valid, gz2, 0.0).to(grad_logits_ptr.dtype.element_ty)
        gz3 = tl.where(valid, gz3, 0.0).to(grad_logits_ptr.dtype.element_ty)

        tl.store(grad_logits_ptr + base + 0, gz0, mask=mask)
        tl.store(grad_logits_ptr + base + 1, gz1, mask=mask)
        tl.store(grad_logits_ptr + base + 2, gz2, mask=mask)
        tl.store(grad_logits_ptr + base + 3, gz3, mask=mask)

    @triton.jit
    def _fused_argmax_cm_kernel(
        logits_ptr,
        targets_ptr,
        cm_ptr,
        n_pix,
        USE_I64: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """Accumulate 4x4 confusion matrix directly from NHWC logits without materializing argmax."""
        pid = tl.program_id(0)
        offs = pid * BLOCK_P + tl.arange(0, BLOCK_P)
        mask = offs < n_pix

        base = offs.to(tl.int64) * 4
        z0 = tl.load(logits_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        z1 = tl.load(logits_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        z2 = tl.load(logits_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        z3 = tl.load(logits_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)

        y = tl.load(targets_ptr + offs, mask=mask, other=255).to(tl.int32)
        valid = mask & (y >= 0) & (y < 4)

        p = tl.where(z1 > z0, 1, 0)
        m01 = tl.maximum(z0, z1)
        p = tl.where(z2 > m01, 2, p)
        m012 = tl.maximum(m01, z2)
        p = tl.where(z3 > m012, 3, p)

        # Unroll 16 confusion matrix bin counts per block -> 16 scalar atomic_adds
        for tc in tl.static_range(4):
            yt = valid & (y == tc)
            for pc in tl.static_range(4):
                cnt = tl.sum((yt & (p == pc)).to(tl.int32), axis=0)
                if USE_I64:
                    tl.atomic_add(cm_ptr + tc * 4 + pc, cnt.to(tl.int64))
                else:
                    tl.atomic_add(cm_ptr + tc * 4 + pc, cnt)


def gpu_u8_to_fp16_norm_color(
    img_u8_nhwc: torch.Tensor,
    color_mats: Optional[torch.Tensor] = None,
    color_bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Single-pass uint8 (B, H, W, 3) -> normalized FP16 channels_last (B, 3, H, W) with 3x3 RGB affine."""
    assert img_u8_nhwc.ndim == 4 and img_u8_nhwc.shape[-1] == 3, f"Expected (B,H,W,3), got {img_u8_nhwc.shape}"
    B, H, W, _ = img_u8_nhwc.shape
    device = img_u8_nhwc.device

    if color_mats is None or color_bias is None:
        eye, zeros = _get_identity_color_params(device)
        if color_mats is None:
            color_mats = eye
        if color_bias is None:
            color_bias = zeros

    if HAS_TRITON and img_u8_nhwc.is_cuda:
        img_c = img_u8_nhwc if img_u8_nhwc.is_contiguous() else img_u8_nhwc.contiguous()
        cm = color_mats if (color_mats.dtype == torch.float32 and color_mats.is_contiguous() and color_mats.device == device) else color_mats.to(device=device, dtype=torch.float32).contiguous()
        cb = color_bias if (color_bias.dtype == torch.float32 and color_bias.is_contiguous() and color_bias.device == device) else color_bias.to(device=device, dtype=torch.float32).contiguous()

        assert cm.shape[-2:] == (3, 3) and (cm.ndim == 2 or cm.shape[0] in (1, B)), (
            f"Expected color_mats (B,3,3), (1,3,3), or (3,3); got {cm.shape}"
        )
        assert cb.shape[-1] == 3 and (cb.ndim == 1 or cb.shape[0] in (1, B)), (
            f"Expected color_bias (B,3), (1,3), or (3,); got {cb.shape}"
        )

        mat_stride_b = 9 if (cm.ndim == 3 and cm.shape[0] == B and B > 1) else 0
        bias_stride_b = 3 if (cb.ndim == 2 and cb.shape[0] == B and B > 1) else 0

        use_out = out
        if use_out is None:
            out_buf = torch.empty((B, 3, H, W), dtype=dtype, device=device, memory_format=torch.channels_last)
        elif use_out.is_contiguous(memory_format=torch.channels_last) and use_out.shape == (B, 3, H, W):
            out_buf = use_out
        else:
            out_buf = torch.empty((B, 3, H, W), dtype=use_out.dtype, device=device, memory_format=torch.channels_last)

        hw = H * W
        BLOCK_P = 2048
        grid = (triton.cdiv(hw, BLOCK_P), B)
        with torch.cuda.device(device):
            _u8_nhwc_to_fp16_cl_norm_color_kernel[grid](
                img_c,
                cm,
                cb,
                out_buf,
                hw,
                mat_stride_b,
                bias_stride_b,
                mean0=float(mean[0]),
                mean1=float(mean[1]),
                mean2=float(mean[2]),
                inv_std0=1.0 / float(std[0]),
                inv_std1=1.0 / float(std[1]),
                inv_std2=1.0 / float(std[2]),
                BLOCK_P=BLOCK_P,
                num_warps=8,
            )
        if use_out is not None and out_buf is not use_out:
            use_out.copy_(out_buf)
            return use_out
        return out_buf

    # Exact PyTorch fallback (CPU or no Triton)
    x = img_u8_nhwc.to(dtype=torch.float32) * (1.0 / 255.0)
    cm = color_mats.to(device=device, dtype=torch.float32)
    if cm.ndim == 2:
        cm = cm.unsqueeze(0)
    cb = color_bias.to(device=device, dtype=torch.float32)
    if cb.ndim == 1:
        cb = cb.unsqueeze(0)
    x = torch.matmul(x.reshape(B, H * W, 3), cm.transpose(-1, -2)).reshape(B, H, W, 3)
    x = (x + cb.view(-1, 1, 1, 3)).clamp_(0.0, 1.0)
    mean_t = torch.tensor(mean, device=device, dtype=torch.float32).view(1, 1, 1, 3)
    inv_std_t = torch.tensor([1.0 / s for s in std], device=device, dtype=torch.float32).view(1, 1, 1, 3)
    x = (x - mean_t).mul_(inv_std_t)
    res_dtype = out.dtype if out is not None else dtype
    res = x.permute(0, 3, 1, 2).to(dtype=res_dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res.contiguous(memory_format=torch.channels_last)


def gpu_uint8_to_fp16_normalize(
    img_u8_nhwc: torch.Tensor,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Convert GPU uint8 (B, H, W, 3) -> normalized (B, 3, H, W) channels_last via fused Triton kernel."""
    eye, zeros = _get_identity_color_params(img_u8_nhwc.device)
    return gpu_u8_to_fp16_norm_color(
        img_u8_nhwc,
        color_mats=eye,
        color_bias=zeros,
        out=None,
        mean=mean,
        std=std,
        dtype=dtype,
    )


def _to_nhwc_contiguous_view(logits: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    """Return a contiguous (N_PIX, 4) view without copying when logits is channels_last."""
    assert logits.ndim == 4 and logits.shape[1] == 4, f"Expected (B,4,H,W), got {logits.shape}"
    nhwc = logits.permute(0, 2, 3, 1)
    if nhwc.is_contiguous():
        return nhwc.reshape(-1, 4), False
    nhwc_c = nhwc.contiguous()
    return nhwc_c.reshape(-1, 4), True


class _FusedCEGlobalDiceFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits,
        targets,
        class_weights,
        tversky_alpha,
        tversky_beta,
        ce_weight,
        dice_weight,
        smooth,
        gamma,
        use_ddp,
    ):
        flat_logits, _ = _to_nhwc_contiguous_view(logits)
        flat_targets = targets.contiguous().reshape(-1)
        n_pix = flat_targets.numel()

        lse = torch.empty((n_pix,), dtype=torch.float32, device=logits.device)
        stats = torch.zeros(10, dtype=torch.float32, device=logits.device)
        BLOCK_P = 2048
        grid = (triton.cdiv(n_pix, BLOCK_P),)
        _fused_ce_dice_fwd_kernel[grid](
            flat_logits,
            flat_targets,
            class_weights,
            tversky_alpha,
            tversky_beta,
            lse,
            stats,
            n_pix,
            gamma=float(gamma),
            BLOCK_P=BLOCK_P,
            num_warps=8,
        )

        world_size = 1
        if use_ddp and dist.is_available() and dist.is_initialized():
            world_size = dist.get_world_size()
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)

        vcnt = torch.clamp(stats[1], min=1.0)
        ce_loss = stats[0] / vcnt
        inter = stats[2:6]
        denom = stats[6:10]
        dice_per_class = (2.0 * inter + smooth) / (denom + smooth)
        dice_loss = 1.0 - dice_per_class.mean()
        loss = ce_weight * ce_loss + dice_weight * dice_loss

        ctx.save_for_backward(flat_logits, flat_targets, class_weights, tversky_alpha, tversky_beta, lse, stats)
        ctx.logits_shape = logits.shape
        ctx.was_channels_last = logits.is_contiguous(memory_format=torch.channels_last)
        ctx.ce_weight = float(ce_weight)
        ctx.dice_weight = float(dice_weight)
        ctx.smooth = float(smooth)
        ctx.gamma = float(gamma)
        ctx.world_scale = float(world_size)
        return loss

    @staticmethod
    def backward(ctx, grad_out):
        flat_logits, flat_targets, class_weights, tversky_alpha, tversky_beta, lse, stats = ctx.saved_tensors
        n_pix = flat_targets.numel()
        grad_flat = torch.empty_like(flat_logits)

        BLOCK_P = 2048
        grid = (triton.cdiv(n_pix, BLOCK_P),)
        _fused_ce_dice_bwd_kernel[grid](
            flat_logits,
            flat_targets,
            class_weights,
            tversky_alpha,
            tversky_beta,
            lse,
            stats,
            grad_out.reshape(1),
            grad_flat,
            n_pix,
            ce_weight=ctx.ce_weight,
            dice_weight=ctx.dice_weight,
            smooth=ctx.smooth,
            world_scale=ctx.world_scale,
            gamma=ctx.gamma,
            BLOCK_P=BLOCK_P,
            num_warps=8,
        )

        B, C, H, W = ctx.logits_shape
        grad_nhwc = grad_flat.view(B, H, W, C)
        grad_logits = grad_nhwc.permute(0, 3, 1, 2)
        if not ctx.was_channels_last:
            grad_logits = grad_logits.contiguous()
        return grad_logits, None, None, None, None, None, None, None, None, None


def reference_ce_global_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_weights: torch.Tensor,
    ce_weight: float = 0.45,
    dice_weight: float = 0.55,
    smooth: float = 1e-4,
    use_ddp: bool = True,
    tversky_alpha: Optional[torch.Tensor] = None,
    tversky_beta: Optional[torch.Tensor] = None,
    gamma: float = 0.0,
) -> torch.Tensor:
    """Exact PyTorch reference implementation matching FusedWeightedCEGlobalDiceLoss."""
    logits_f = logits.float()
    valid = (targets >= 0) & (targets < 4)
    safe_t = torch.where(valid, targets, 0).long()

    log_probs = F.log_softmax(logits_f, dim=1)
    probs = log_probs.exp()
    nll = (-torch.gather(log_probs, 1, safe_t.unsqueeze(1)).squeeze(1)).clamp(min=0.0)
    w_pix = class_weights[safe_t]
    ce_pix = nll * w_pix
    if gamma > 0.0:
        p_t = torch.gather(probs, 1, safe_t.unsqueeze(1)).squeeze(1)
        mod = torch.clamp(1.0 - p_t, min=1e-6).pow(gamma)
        ce_pix = ce_pix * mod
    ce_sum = (ce_pix * valid).sum()
    vcnt = valid.sum().float()

    one_hot = F.one_hot(safe_t, num_classes=4).permute(0, 3, 1, 2).float()
    one_hot = one_hot * valid.unsqueeze(1)
    probs_v = probs * valid.unsqueeze(1)
    inter = (probs_v * one_hot).sum(dim=(0, 2, 3))

    if tversky_alpha is None:
        alpha = torch.full((4,), 0.5, dtype=torch.float32, device=logits.device)
    else:
        alpha = tversky_alpha.to(device=logits.device, dtype=torch.float32)
    if tversky_beta is None:
        beta = torch.full((4,), 0.5, dtype=torch.float32, device=logits.device)
    else:
        beta = tversky_beta.to(device=logits.device, dtype=torch.float32)

    p_sum = probs_v.sum(dim=(0, 2, 3))
    t_sum = one_hot.sum(dim=(0, 2, 3))
    denom = 2.0 * ((1.0 - alpha - beta) * inter + alpha * p_sum + beta * t_sum)

    if use_ddp and dist.is_available() and dist.is_initialized():
        vec = torch.cat([ce_sum.view(1), vcnt.view(1), inter, denom], dim=0)
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        ce_sum, vcnt, inter, denom = vec[0], vec[1], vec[2:6], vec[6:10]
        world_scale = float(dist.get_world_size())
    else:
        world_scale = 1.0

    ce_loss = ce_sum / torch.clamp(vcnt, min=1.0)
    dice_loss = 1.0 - ((2.0 * inter + smooth) / (denom + smooth)).mean()
    total = ce_weight * ce_loss + dice_weight * dice_loss
    if world_scale > 1.0 and total.requires_grad:
        total = total * world_scale + (total.detach() * (1.0 - world_scale))
    return total


class FusedWeightedCEGlobalDiceLoss(nn.Module):
    """Fused Triton Weighted Focal/CE + DDP-Global Soft-Tversky/Dice Loss (4 classes, ignore=255)."""

    def __init__(
        self,
        class_weights: Tuple[float, float, float, float] = (1.0, 2.8, 3.2, 1.15),
        ce_weight: float = 0.45,
        dice_weight: float = 0.55,
        smooth: float = 1e-4,
        use_ddp: bool = True,
        force_pytorch: bool = False,
        tversky_alpha: Tuple[float, float, float, float] = (0.5, 0.5, 0.5, 0.5),
        tversky_beta: Tuple[float, float, float, float] = (0.5, 0.5, 0.5, 0.5),
        gamma: float = 0.0,
    ):
        super().__init__()
        self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))
        self.register_buffer("tversky_alpha", torch.tensor(tversky_alpha, dtype=torch.float32))
        self.register_buffer("tversky_beta", torch.tensor(tversky_beta, dtype=torch.float32))
        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)
        self.smooth = float(smooth)
        self.gamma = float(gamma)
        self.use_ddp = bool(use_ddp)
        self.force_pytorch = bool(force_pytorch)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if HAS_TRITON and not self.force_pytorch and logits.is_cuda:
            return _FusedCEGlobalDiceFn.apply(
                logits,
                targets,
                self.class_weights,
                self.tversky_alpha,
                self.tversky_beta,
                self.ce_weight,
                self.dice_weight,
                self.smooth,
                self.gamma,
                self.use_ddp,
            )
        return reference_ce_global_dice_loss(
            logits,
            targets,
            self.class_weights,
            self.ce_weight,
            self.dice_weight,
            self.smooth,
            self.use_ddp,
            tversky_alpha=self.tversky_alpha,
            tversky_beta=self.tversky_beta,
            gamma=self.gamma,
        )


def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    """Compute exact gradient of the Lovasz extension of Jaccard loss w.r.t. sorted errors."""
    p = gt_sorted.numel()
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.cumsum(0)
    union = gts + (1.0 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union.clamp(min=1.0)
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def lovasz_softmax_loss(
    probs_fp32: torch.Tensor,
    targets: torch.Tensor,
    ignore: int = 255,
    per_image: bool = False,
) -> torch.Tensor:
    """Vectorized GPU Lovasz-Softmax loss (Berman et al.) for direct IoU/Dice boundary optimization."""
    assert probs_fp32.ndim == 4, f"Expected (B, C, H, W) probs, got {probs_fp32.shape}"
    B, C, _, _ = probs_fp32.shape
    probs_f = probs_fp32.float()

    def _lovasz_flat(p_flat: torch.Tensor, t_flat: torch.Tensor) -> torch.Tensor:
        if ignore is not None:
            valid = (t_flat != ignore) & (t_flat >= 0) & (t_flat < C)
            p_v = p_flat[valid]
            t_v = t_flat[valid]
        else:
            p_v = p_flat
            t_v = t_flat

        if p_v.numel() == 0:
            return p_flat.sum() * 0.0

        total_loss = p_v.new_zeros(())
        present_cnt = p_v.new_zeros(())
        for c in range(C):
            fg = (t_v == c).to(p_v.dtype)
            gts = fg.sum()
            present = (gts > 0).to(p_v.dtype)
            errors = (fg - p_v[:, c]).abs()
            errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
            with torch.no_grad():
                fg_sorted = fg[perm]
                grad = _lovasz_grad(fg_sorted)
            total_loss = total_loss + torch.dot(errors_sorted, grad) * present
            present_cnt = present_cnt + present
        return total_loss / present_cnt.clamp(min=1.0)

    if per_image:
        losses = []
        for b in range(B):
            pf = probs_f[b].permute(1, 2, 0).reshape(-1, C)
            tf = targets[b].reshape(-1)
            losses.append(_lovasz_flat(pf, tf))
        return torch.stack(losses).mean()

    if not per_image and (probs_f.shape[-2] >= 512 and probs_f.shape[-1] >= 512 and B >= 6):
        probs_s = probs_f[:, :, ::2, ::2]
        targets_s = targets[:, ::2, ::2]
        pf = probs_s.permute(0, 2, 3, 1).reshape(-1, C)
        tf = targets_s.reshape(-1)
        return _lovasz_flat(pf, tf)

    pf = probs_f.permute(0, 2, 3, 1).reshape(-1, C)
    tf = targets.reshape(-1)
    return _lovasz_flat(pf, tf)


@torch.no_grad()
def update_confusion_matrix(logits: torch.Tensor, targets: torch.Tensor, cm: torch.Tensor) -> None:
    """Update 4x4 int64/int32 confusion matrix in-place with zero intermediate allocations."""
    if HAS_TRITON and logits.is_cuda and cm.dtype in (torch.int32, torch.int64):
        flat_logits, _ = _to_nhwc_contiguous_view(logits)
        flat_targets = targets.contiguous().reshape(-1)
        n_pix = flat_targets.numel()
        BLOCK_P = 2048
        grid = (triton.cdiv(n_pix, BLOCK_P),)
        _fused_argmax_cm_kernel[grid](
            flat_logits,
            flat_targets,
            cm,
            n_pix,
            USE_I64=(cm.dtype == torch.int64),
            BLOCK_P=BLOCK_P,
            num_warps=8,
        )
        return

    pred = logits.argmax(dim=1).reshape(-1)
    tgt = targets.reshape(-1)
    valid = (tgt >= 0) & (tgt < 4)
    idx = tgt[valid].to(torch.int64) * 4 + pred[valid].to(torch.int64)
    cm.add_(torch.bincount(idx, minlength=16).view(4, 4).to(cm.dtype))


def inspect_triton_compile_info(device: torch.device) -> dict:
    """Inspect static register/spill counts for Triton segmentation kernels."""
    if not HAS_TRITON or not torch.cuda.is_available():
        return {"has_triton": False}
    info: Dict[str, object] = {"has_triton": True}
    try:
        z = torch.empty((2048, 4), dtype=torch.float16, device=device)
        y = torch.empty((2048,), dtype=torch.uint8, device=device)
        w = torch.ones((4,), dtype=torch.float32, device=device)
        a = torch.full((4,), 0.5, dtype=torch.float32, device=device)
        b = torch.full((4,), 0.5, dtype=torch.float32, device=device)
        lse = torch.empty((2048,), dtype=torch.float32, device=device)
        st = torch.zeros((10,), dtype=torch.float32, device=device)
        go = torch.ones((1,), dtype=torch.float32, device=device)
        gz = torch.empty_like(z)
        cm = torch.zeros((4, 4), dtype=torch.int64, device=device)
        img = torch.empty((1, 64, 64, 3), dtype=torch.uint8, device=device)
        out = torch.empty((1, 3, 64, 64), dtype=torch.float16, device=device, memory_format=torch.channels_last)
        cmat = torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0).contiguous()
        cbias = torch.zeros((1, 3), dtype=torch.float32, device=device).contiguous()

        c_norm = _u8_nhwc_to_fp16_cl_norm_color_kernel.warmup(
            img,
            cmat,
            cbias,
            out,
            4096,
            0,
            0,
            mean0=0.485,
            mean1=0.456,
            mean2=0.406,
            inv_std0=1.0 / 0.229,
            inv_std1=1.0 / 0.224,
            inv_std2=1.0 / 0.225,
            BLOCK_P=2048,
            num_warps=8,
            grid=(2, 1),
        )
        c_fwd = _fused_ce_dice_fwd_kernel.warmup(
            z, y, w, a, b, lse, st, 2048, gamma=0.0, BLOCK_P=2048, num_warps=8, grid=(1,)
        )
        c_bwd = _fused_ce_dice_bwd_kernel.warmup(
            z,
            y,
            w,
            a,
            b,
            lse,
            st,
            go,
            gz,
            2048,
            ce_weight=0.45,
            dice_weight=0.55,
            smooth=1e-4,
            world_scale=1.0,
            gamma=0.0,
            BLOCK_P=2048,
            num_warps=8,
            grid=(1,),
        )
        c_cm = _fused_argmax_cm_kernel.warmup(z, y, cm, 2048, USE_I64=True, BLOCK_P=2048, num_warps=8, grid=(1,))
        for name, comp in [
            ("u8_to_fp16_norm_color", c_norm),
            ("ce_dice_fwd", c_fwd),
            ("ce_dice_bwd", c_bwd),
            ("argmax_cm", c_cm),
        ]:
            info[name] = {
                "n_regs": getattr(comp, "n_regs", None),
                "n_spills": getattr(comp, "n_spills", None),
            }
    except Exception as exc:
        info["inspect_err"] = str(exc)
    return info


def dice_from_confusion_matrix(cm: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Compute per-class global Dice and macro-average Dice from a 4x4 confusion matrix."""
    cm_f = cm.float()
    tp = torch.diag(cm_f)
    pred_sum = cm_f.sum(dim=0)
    tgt_sum = cm_f.sum(dim=1)
    denom = pred_sum + tgt_sum
    dice = torch.where(denom > 0, 2.0 * tp / denom, torch.ones_like(denom))
    return dice, float(dice.mean().item())
