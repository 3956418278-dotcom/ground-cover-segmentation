"""Round 1 Kaggle Cloud Kernel: Contiguous shard build, raw-RGB purity visual audit, Triton profiler & F/C RLE lock."""

import argparse
import json
import os
import shutil
import time
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.datasets_cloud import (
    _find_attached_prebuilt_shards,
    compute_dhash64,
    compute_target_lab_stats,
    discover_input_mounts,
    inspect_all_mounts,
    load_tile_from_record,
    prepare_contiguous_shards,
)
from src.engine.infer_calibrate import (
    PALETTE_RGB,
    _build_d4_batch_u8,
    _invert_d4_probs_mean,
    calibrate_class_multipliers,
    generate_submission_csv,
    load_ckpt_model,
)
from src.engine.train_ddp import benchmark_triton_vs_eager, train_ddp_job
from src.models.architectures import build_model
from src.ops.fast_rle import rle_encode_binary_fast, rle_encode_numpy
from src.ops.triton_seg_ops import (
    HAS_TRITON,
    FusedWeightedCEGlobalDiceLoss,
    gpu_u8_to_fp16_norm_color,
    reference_ce_global_dice_loss,
    update_confusion_matrix,
)


def audit_rle_parity() -> None:
    rng = np.random.default_rng(123)
    for order in ("F", "C"):
        for _ in range(12):
            m = (rng.random((64, 80)) > 0.72).astype(np.uint8)
            assert rle_encode_binary_fast(m, order=order) == rle_encode_numpy(m, order=order)
        assert rle_encode_binary_fast(np.zeros((32, 32), dtype=np.uint8), order=order) == " "
    print("[PASS] C RLE encoder matches NumPy reference bit-for-bit on F & C orders.", flush=True)


def audit_d4_tta_parity(device: torch.device) -> None:
    yy = torch.arange(32, device=device, dtype=torch.uint8).view(32, 1, 1).expand(32, 32, 3)
    xx = torch.arange(32, device=device, dtype=torch.uint8).view(1, 32, 1).expand(32, 32, 3)
    asym_u8 = (yy * 5 + xx * 3).contiguous()
    d4_u8 = _build_d4_batch_u8(asym_u8)
    # Pad 3 channels to 4 channels in NCHW float32 to pass through _invert_d4_probs_mean
    d4_f = d4_u8.permute(0, 3, 1, 2).float()
    d4_4ch = torch.cat([d4_f, d4_f[:, :1]], dim=1)
    inv_mean = _invert_d4_probs_mean(d4_4ch)[0, :3].permute(1, 2, 0)
    max_err = float((inv_mean - asym_u8.float()).abs().max().item())
    assert max_err < 1e-5, f"D4 TTA inverse mismatch: max_err={max_err}"
    print("[PASS] Batched GPU 8-view D4 TTA forward+inverse exact symmetry verified.", flush=True)


def audit_triton_ops_parity(device: torch.device) -> Dict:
    torch.manual_seed(7)

    # 1. Test gpu_u8_to_fp16_norm_color vs PyTorch fallback math
    img_u8 = torch.randint(0, 256, (4, 64, 64, 3), device=device, dtype=torch.uint8)
    cmat = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0).repeat(4, 1, 1) * 0.92
    cbias = torch.tensor([[0.02, -0.01, 0.015]] * 4, device=device, dtype=torch.float32)
    out_tr = gpu_u8_to_fp16_norm_color(img_u8, cmat, cbias, dtype=torch.float16)
    x_ref = img_u8.float() / 255.0
    x_ref = torch.matmul(x_ref.reshape(4, -1, 3), cmat.transpose(-1, -2)).reshape(4, 64, 64, 3)
    x_ref = (x_ref + cbias.view(4, 1, 1, 3)).clamp(0.0, 1.0)
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 1, 1, 3)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 1, 1, 3)
    out_ref = ((x_ref - mean_t) / std_t).permute(0, 3, 1, 2).half()
    norm_diff = float((out_tr.float() - out_ref.float()).abs().max().item())
    assert norm_diff < 5e-3, f"Triton color-norm mismatch: {norm_diff}"

    # 2. Test FusedWeightedCEGlobalDiceLoss with Tversky alpha/beta in FP32 & FP16
    logits_ref = torch.randn(4, 4, 128, 128, device=device, dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, 5, (4, 128, 128), device=device, dtype=torch.long)
    targets = torch.where(targets == 4, torch.full_like(targets, 255), targets)

    cw = torch.tensor([1.0, 2.8, 3.2, 1.15], device=device, dtype=torch.float32)
    ta = torch.tensor([0.5, 0.45, 0.45, 0.5], device=device, dtype=torch.float32)
    tb = torch.tensor([0.5, 0.55, 0.55, 0.5], device=device, dtype=torch.float32)
    loss_ref = reference_ce_global_dice_loss(
        logits_ref, targets, cw, 0.45, 0.55, 1e-4, use_ddp=False, tversky_alpha=ta, tversky_beta=tb
    )
    loss_ref.backward()
    grad_ref = logits_ref.grad.detach().clone()

    logits_tr = logits_ref.detach().clone().to(memory_format=torch.channels_last).requires_grad_(True)
    crit = FusedWeightedCEGlobalDiceLoss(
        use_ddp=False,
        tversky_alpha=(0.5, 0.45, 0.45, 0.5),
        tversky_beta=(0.5, 0.55, 0.55, 0.5),
    ).to(device)
    loss_tr = crit(logits_tr, targets.to(torch.uint8))
    loss_tr.backward()

    torch.testing.assert_close(loss_tr, loss_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(logits_tr.grad, grad_ref, atol=1e-4, rtol=1e-4)

    logits_16 = logits_ref.detach().clone().half().to(memory_format=torch.channels_last).requires_grad_(True)
    loss_16 = crit(logits_16, targets.to(torch.uint8))
    loss_16.backward()
    torch.testing.assert_close(loss_16.float(), loss_ref, atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(logits_16.grad.float(), grad_ref, atol=5e-3, rtol=5e-3)

    # 3. Test Triton int64 confusion matrix kernel vs PyTorch bincount
    cm_tr = torch.zeros((4, 4), dtype=torch.int64, device=device)
    update_confusion_matrix(logits_16.detach(), targets.to(torch.uint8), cm_tr)
    pred = logits_16.detach().argmax(dim=1).reshape(-1)
    tgt_f = targets.reshape(-1)
    val_m = (tgt_f >= 0) & (tgt_f < 4)
    cm_ref = torch.bincount(tgt_f[val_m] * 4 + pred[val_m], minlength=16).view(4, 4)
    assert torch.equal(cm_tr, cm_ref), "Confusion matrix kernel mismatch!"

    print(f"[PASS] All Triton operators (color-norm, Tversky-CE fwd/bwd, int64 CM) verified (HAS_TRITON={HAS_TRITON}).", flush=True)
    return {
        "has_triton": HAS_TRITON,
        "color_norm_fp16_max_diff": norm_diff,
        "fp32_fwd_diff": float((loss_tr - loss_ref).abs().item()),
        "fp32_grad_max_diff": float((logits_tr.grad - grad_ref).abs().max().item()),
        "fp16_fwd_diff": float((loss_16.float() - loss_ref).abs().item()),
    }


def save_pure_rgb_vs_mask_grid(train_recs: List[Dict], out_png: str) -> None:
    """Render 3-column raw-input purity audit directly from the binary training shards:
    Column 1: Pure Raw Input RGB (exact model input — zero overlays/annotations!)
    Column 2: Separate 4-Class Target Mask (Gray=Other, Red=Building, Blue=Water, Green=Tree, Black=Ignore)
    Column 3: Human Alignment QA Blend (never fed to model)
    """
    by_ds: Dict[str, List[Dict]] = {}
    for r in train_recs:
        if r.get("has_b") and r.get("has_t"):
            by_ds.setdefault(r["dataset"], []).append(r)
    for r in train_recs:
        if (r.get("has_b") or r.get("has_w")) and len(by_ds.get(r["dataset"], [])) < 2:
            by_ds.setdefault(r["dataset"], []).append(r)
    for r in train_recs:
        if len(by_ds.get(r["dataset"], [])) < 2:
            by_ds.setdefault(r["dataset"], []).append(r)

    rows_to_plot = []
    for ds in sorted(by_ds.keys()):
        for rec in by_ds[ds][:2]:
            rows_to_plot.append((ds, rec))

    n_rows = max(1, len(rows_to_plot))
    fig, axes = plt.subplots(n_rows, 3, figsize=(13.5, 4.1 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    fd_cache: Dict[str, int] = {}
    try:
        for row_idx, (ds, rec) in enumerate(rows_to_plot):
            img_rgb, m_c = load_tile_from_record(rec, fd_cache=fd_cache)
            vis_m = np.where(m_c[..., None] < 4, PALETTE_RGB[np.minimum(m_c, 3)], 0).astype(np.uint8)
            qa_blend = np.where(
                m_c[..., None] < 4,
                (0.58 * img_rgb + 0.42 * vis_m).astype(np.uint8),
                (0.35 * img_rgb).astype(np.uint8),
            )

            axes[row_idx, 0].imshow(img_rgb)
            axes[row_idx, 0].set_title(f"[{ds}] Pure Raw Input RGB (Actual Model Input)", fontsize=9.5, fontweight="bold")
            axes[row_idx, 0].axis("off")

            axes[row_idx, 1].imshow(vis_m)
            axes[row_idx, 1].set_title(
                f"[{ds}] Separate 4-Class Mask (B={rec['has_b']} W={rec['has_w']} T={rec['has_t']})",
                fontsize=9.5,
            )
            axes[row_idx, 1].axis("off")

            axes[row_idx, 2].imshow(qa_blend)
            axes[row_idx, 2].set_title(f"[{ds}] Human Alignment QA Overlay (Black=Ignore255)", fontsize=9.5)
            axes[row_idx, 2].axis("off")
    finally:
        for fd in fd_cache.values():
            try:
                os.close(fd)
            except OSError:
                pass

    plt.tight_layout()
    plt.savefig(out_png, dpi=145, bbox_inches="tight")
    plt.close(fig)


def run_antileakage_check_from_shards(train_recs: List[Dict], val_dir: str, test_dir: str) -> Dict:
    target_hashes = set()
    for d in (val_dir, test_dir):
        if not d or not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            if fn.endswith(".png"):
                im = cv2.imread(os.path.join(d, fn))
                if im is not None:
                    target_hashes.add(compute_dhash64(im))

    hits = 0
    step = max(1, len(train_recs) // 3000)
    checked = 0
    fd_cache: Dict[str, int] = {}
    try:
        for rec in train_recs[::step]:
            img_rgb, _ = load_tile_from_record(rec, fd_cache=fd_cache)
            h = compute_dhash64(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
            if h in target_hashes:
                hits += 1
            checked += 1
    finally:
        for fd in fd_cache.values():
            try:
                os.close(fd)
            except OSError:
                pass
    return {"target_hashes": len(target_hashes), "checked_train_tiles": checked, "exact_dhash_hits": hits}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-parents-per-ds", type=int, default=None)
    parser.add_argument("--skip-schema-walk", action="store_true")
    args = parser.parse_args()

    out_dir = "/kaggle/working"
    shard_dir = "/tmp/gc_shards"
    done_flag = os.path.join(shard_dir, "rank0_recon_done.json")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(shard_dir, exist_ok=True)

    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if rank == 0:
        # 1. Hardware & Disk Recon
        hw = {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu_count": torch.cuda.device_count(),
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "disk_working_gb": round(shutil.disk_usage("/kaggle/working").free / (1024 ** 3), 2),
            "disk_tmp_gb": round(shutil.disk_usage("/tmp").free / (1024 ** 3), 2),
            "cpu_count": os.cpu_count(),
        }
        print("HARDWARE:", json.dumps(hw, indent=2), flush=True)

        # 2. Mount & Schema Recon (skip slow 46k-file walk if prebuilt shards are attached or flag passed)
        if args.skip_schema_walk or _find_attached_prebuilt_shards("/kaggle/input") is not None:
            mounts = discover_input_mounts("/kaggle/input")
            schema_report = {"mounts": mounts, "note": "fast_mount_discovery"}
        else:
            schema_report = inspect_all_mounts("/kaggle/input")
            mounts = schema_report["mounts"]
        print("MOUNTS:", json.dumps(mounts, indent=2), flush=True)
        with open(os.path.join(out_dir, "recon_schema.json"), "w", encoding="utf-8") as f:
            json.dump(schema_report, f, indent=2)

        # 3. Target CIE-LAB Stats
        target_stats = compute_target_lab_stats(mounts["val_dir"], mounts["test_dir"])
        with open(os.path.join(out_dir, "target_lab_stats.json"), "w", encoding="utf-8") as f:
            json.dump(target_stats, f, indent=2)
        print("TARGET LAB MEAN:", target_stats["val_lab_mean"], "TEST MEAN:", target_stats["test_lab_mean_200"], flush=True)

        # 4. Contiguous Binary Shards + Raw-RGB Purity Audit
        t0 = time.perf_counter()
        train_recs, val_recs, manifest_summary = prepare_contiguous_shards(
            mounts,
            shard_dir=shard_dir,
            val_ratio=0.065,
            seed=42,
            max_workers=4,
            target_lab_stats=target_stats,
            max_parents_per_dataset=args.max_parents_per_ds,
        )
        manifest_summary["shard_build_sec"] = round(time.perf_counter() - t0, 2)
        print("MANIFEST & PURITY SUMMARY:", json.dumps(manifest_summary, indent=2), flush=True)
        min_req = 3000 if args.max_parents_per_ds else 20000
        assert manifest_summary["n_unique_train"] >= min_req, f"Expected >={min_req} unique train tiles, got {manifest_summary['n_unique_train']}"

        save_pure_rgb_vs_mask_grid(train_recs, os.path.join(out_dir, "recon_pure_rgb_vs_mask.png"))
        leak_stats = run_antileakage_check_from_shards(train_recs, mounts["val_dir"], mounts["test_dir"])
        print("ANTI-LEAKAGE:", json.dumps(leak_stats), flush=True)

        # 5. Operator Unit Tests, 3-Family Model Smoke Test & Leak-Free Profiler Benchmark
        audit_rle_parity()
        audit_d4_tta_parity(device)
        triton_parity = audit_triton_ops_parity(device)

        model_smoke = {}
        for arch_name, sz_test in [("convnext_base", 512), ("dinov2_base_dpt", 518), ("swin_base", 512)]:
            m_test = build_model(arch_name, num_classes=4, pretrained=True, img_size=sz_test).to(device).to(memory_format=torch.channels_last)
            x_t = torch.randn(2, 3, sz_test, sz_test, device=device, dtype=torch.float16).to(memory_format=torch.channels_last)
            y_t = torch.randint(0, 4, (2, sz_test, sz_test), device=device, dtype=torch.uint8)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out_t = m_test(x_t)
                loss_t = FusedWeightedCEGlobalDiceLoss(use_ddp=False).to(device)(out_t, y_t)
            loss_t.backward()
            model_smoke[arch_name] = {
                "out_shape": list(out_t.shape),
                "params_m": round(sum(p.numel() for p in m_test.parameters()) / 1e6, 2),
                "trainable_params_m": round(sum(p.numel() for p in m_test.parameters() if p.requires_grad) / 1e6, 2),
            }
            del m_test, x_t, y_t, out_t, loss_t
            torch.cuda.empty_cache()
        print("MODEL SMOKE TEST:", json.dumps(model_smoke), flush=True)

        prof_results = benchmark_triton_vs_eager(
            train_recs, target_lab_stats=target_stats, arch="convnext_base", img_size=512, batch_size_per_gpu=8, steps=24
        )
        print("PROFILER BENCHMARK:", json.dumps(prof_results, indent=2), flush=True)

        with open(os.path.join(out_dir, "phase1_report.json"), "w", encoding="utf-8") as f:
            json.dump({
                "hardware": hw,
                "manifest_summary": manifest_summary,
                "anti_leakage": leak_stats,
                "triton_parity": triton_parity,
                "model_smoke": model_smoke,
                "profiler_benchmark": prof_results,
            }, f, indent=2)

        tmp_done = done_flag + ".tmp"
        with open(tmp_done, "w", encoding="utf-8") as f:
            json.dump({"mounts": mounts}, f)
        os.replace(tmp_done, done_flag)
    else:
        while not os.path.exists(done_flag):
            time.sleep(1.0)
        with open(done_flag, "r", encoding="utf-8") as f:
            mounts = json.load(f)["mounts"]
        with open(os.path.join(shard_dir, "index.json"), "r", encoding="utf-8") as f:
            cached = json.load(f)
        train_recs, val_recs = cached["train_recs"], cached["val_recs"]
        with open(os.path.join(out_dir, "target_lab_stats.json"), "r", encoding="utf-8") as f:
            target_stats = json.load(f)

    # 6. Fast 4-Epoch 2x T4 DDP Probe on Clean Full-Canopy Tiles for F vs C RLE Verification
    clean_pool = [r for r in train_recs if r.get("dataset") in ("openearthmap", "landcoverai", "isprs")]
    if len(clean_pool) < 6000:
        clean_pool = train_recs
    rare_probe = [r for r in clean_pool if (r.get("has_b") or r.get("has_w"))][:4800]
    gen_probe = [r for r in clean_pool if not (r.get("has_b") or r.get("has_w"))][:2700]
    probe_train = rare_probe + gen_probe
    clean_val = [r for r in val_recs if r.get("dataset") in ("openearthmap", "landcoverai", "isprs")]
    probe_val = (clean_val if len(clean_val) >= 300 else val_recs)[:600]
    probe_dir = "/tmp/probe_run"

    train_ddp_job(
        probe_train,
        probe_val,
        target_stats,
        out_dir=probe_dir,
        arch="convnext_small",
        img_size=512,
        epochs=4,
        batch_size_per_gpu=10,
        grad_accum_steps=1,
        head_lr=4e-4,
        backbone_lr=1e-4,
        num_workers=2,
        two_stage=False,
    )

    if rank == 0:
        ckpt_path = os.path.join(probe_dir, "best_convnext_small.pt")
        oof_path = os.path.join(probe_dir, "oof_convnext_small.npz")
        mult = None
        if os.path.exists(oof_path):
            oof = np.load(oof_path)
            cal = calibrate_class_multipliers([oof["probs"]], oof["targets"])
            mult = cal["multipliers"]
            print("PROBE OOF CALIBRATION:", json.dumps(cal, indent=2), flush=True)

        mdl, sz, _ = load_ckpt_model(ckpt_path, device)
        generate_submission_csv(
            mounts["test_dir"],
            [(mdl, sz, 1.0)],
            os.path.join(out_dir, "sub_probe_F.csv"),
            device,
            rle_order="F",
            multipliers=mult,
            use_d4=True,
            stats_out_json=os.path.join(out_dir, "probe_pred_stats.json"),
        )
        generate_submission_csv(
            mounts["test_dir"],
            [(mdl, sz, 1.0)],
            os.path.join(out_dir, "sub_probe_C.csv"),
            device,
            rle_order="C",
            multipliers=mult,
            use_d4=True,
        )
        print("[DONE] Round 1 complete. Emitted sub_probe_F.csv and sub_probe_C.csv.", flush=True)


if __name__ == "__main__":
    main()
