"""Round 2 Kaggle Cloud Kernel: Full >35k-tile Two-Stage DDP training on 2x Tesla T4 with contiguous SSD shards."""

import argparse
import json
import os
import time
import numpy as np
import torch

from src.data.datasets_cloud import (
    compute_target_lab_stats,
    discover_input_mounts,
    prepare_contiguous_shards,
)
from src.engine.infer_calibrate import (
    calibrate_class_multipliers,
    generate_submission_csv,
    load_ckpt_model,
)
from src.engine.train_ddp import train_ddp_job


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--arch",
        type=str,
        default="convnext_base",
        choices=["convnext_base", "dinov2_base_dpt", "swin_base"],
    )
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--head-lr", type=float, default=3.5e-4)
    parser.add_argument("--backbone-lr", type=float, default=8e-5)
    parser.add_argument("--rle-order", type=str, default="F")
    parser.add_argument("--infer-only", action="store_true")
    args = parser.parse_args()

    out_dir = "/kaggle/working"
    shard_dir = "/tmp/gc_shards"
    ready_flag = os.path.join(shard_dir, "shards_ready.flag")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(shard_dir, exist_ok=True)

    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    mounts = discover_input_mounts("/kaggle/input")
    target_stats = compute_target_lab_stats(mounts["val_dir"], mounts["test_dir"])

    # Rank 0 builds contiguous /tmp binary shards once before DDP init (zero NCCL timeout risk)
    if rank == 0:
        t0 = time.perf_counter()
        train_recs, val_recs, manifest_summary = prepare_contiguous_shards(
            mounts,
            shard_dir=shard_dir,
            val_ratio=0.065,
            seed=42,
            max_workers=4,
            target_lab_stats=target_stats,
        )
        manifest_summary["shard_build_sec"] = round(time.perf_counter() - t0, 2)
        assert manifest_summary["n_unique_train"] >= 20000, (
            f"Expected >=20,000 unique train tiles, got {manifest_summary['n_unique_train']}"
        )
        with open(os.path.join(out_dir, f"manifest_{args.arch}.json"), "w", encoding="utf-8") as f:
            json.dump(manifest_summary, f, indent=2)
        print(
            f"Prepared contiguous shards in {manifest_summary['shard_build_sec']}s: "
            f"n_unique_train={manifest_summary['n_unique_train']}, n_val={manifest_summary['n_val']}, "
            f"by_dataset={manifest_summary['train_by_dataset']}, purity={manifest_summary.get('purity_audit')}",
            flush=True,
        )
        with open(ready_flag, "w", encoding="utf-8") as f:
            f.write("ok\n")
    else:
        while not os.path.exists(ready_flag):
            time.sleep(1.0)
        with open(os.path.join(shard_dir, "index.json"), "r", encoding="utf-8") as f:
            cached = json.load(f)
        train_recs, val_recs, manifest_summary = cached["train_recs"], cached["val_recs"], cached["summary"]

    # Stage 1 visits 100% of all unique tiles per epoch (+ GPU ClassMix p=0.42); Stage 2 uses domain+rare weighted sampling
    if rank == 0:
        print(
            f"Training {args.arch} @ {args.img_size}: unique_train={len(train_recs)}, "
            f"val={len(val_recs)}, world_size={world_size}, eff_global_batch={args.batch_size * world_size * args.grad_accum}",
            flush=True,
        )

    if not args.infer_only:
        train_ddp_job(
            train_recs,
            val_recs,
            target_stats,
            out_dir=out_dir,
            arch=args.arch,
            img_size=args.img_size,
            epochs=args.epochs,
            batch_size_per_gpu=args.batch_size,
            grad_accum_steps=args.grad_accum,
            head_lr=args.head_lr,
            backbone_lr=args.backbone_lr,
            class_weights=(1.0, 2.8, 3.2, 1.15),
            ce_weight=0.45,
            dice_weight=0.55,
            num_workers=2,
            two_stage=True,
        )

    # Rank 0 runs clean-taxonomy OOF global-Dice calibration + batched Multi-Scale 8-view D4 TTA standalone submission
    if rank == 0:
        ckpt_path = os.path.join(out_dir, f"best_{args.arch}.pt")
        oof_path = os.path.join(out_dir, f"oof_{args.arch}.npz")
        cal_info = {}
        mult = None
        min_b, min_w = 0, 0
        if os.path.exists(oof_path):
            oof = np.load(oof_path)
            cal_info = calibrate_class_multipliers([oof["probs"]], oof["targets"])
            mult = cal_info["multipliers"]
            min_b = cal_info.get("min_area_512", {}).get("buildings", 0)
            min_w = cal_info.get("min_area_512", {}).get("water", 0)
            with open(os.path.join(out_dir, f"calibration_{args.arch}.json"), "w", encoding="utf-8") as f:
                json.dump(cal_info, f, indent=2)
            print(f"[{args.arch}] Clean-OOF Calibration:", json.dumps(cal_info, indent=2), flush=True)

        device = torch.device("cuda:0")
        mdl, sz, _ = load_ckpt_model(ckpt_path, device)
        primary_order = args.rle_order.upper()
        alt_order = "C" if primary_order == "F" else "F"
        sub_path = os.path.join(out_dir, f"submission_{args.arch}_{primary_order}.csv")
        sub_alt_path = os.path.join(out_dir, f"submission_{args.arch}_{alt_order}.csv")
        generate_submission_csv(
            mounts["test_dir"],
            [(mdl, sz, 1.0)],
            sub_path,
            device=device,
            rle_order=primary_order,
            multipliers=mult,
            use_d4=True,
            scales=(1.0, 1.25),
            min_area_b=min_b,
            min_area_w=min_w,
            stats_out_json=os.path.join(out_dir, f"test_pred_stats_{args.arch}.json"),
            out_csv_alt_order=sub_alt_path,
        )
        print(f"[{args.arch}] Saved dual-order MS+D4-TTA submissions to {sub_path} & {sub_alt_path}", flush=True)


if __name__ == "__main__":
    main()
