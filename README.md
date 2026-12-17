# Ground Cover Segmentation — Multi-Architecture DDP, Custom Triton Kernels & 1:1 Tiled Inference

End-to-end semantic segmentation pipeline for the **Ground Cover Segmentation Challenge (Duality AI + Lunate AI)** across four target classes (`0: other`, `1: buildings`, `2: water`, `3: trees`). The repository includes custom zero-spill Triton kernels (`sm_75` / `sm_89`), a `38,061`-tile contiguous binary shard dataset builder with four-stage raw-RGB purity filtering, multi-architecture Two-Stage DDP training (`ConvNeXt-Base`, `DINOv2-ViT-B/14-Reg4 DPT`, `Swin-Base`), target-domain `DACS` specialist refinement, and native `1:1` GSD sliding-window inference.

## Results Summary

| Model / Ensemble Configuration | Scene-Disjoint Val Macro-Dice | Public LB | Private LB |
| :--- | :---: | :---: | :---: |
| Competition 1st Place Baseline | — | `0.75778` | `0.69735` |
| `ConvNeXt-Base` + 1/2-Res Edge UPerNet (`35,924` tiles, 5 ep) | `0.90672` | `0.74253` | `0.70041` |
| `Swin-Base` + 1/2-Res Edge UPerNet (`35,924` tiles, 5 ep) | `0.90959` | `0.75406` | `0.73043` |
| `DINOv2-ViT-B/14-Reg4` + RGB-Stem DPT (`35,924` tiles, 5 ep) | `0.91859` | `0.77309` | `0.71986` |
| `DINOv2 + ConvNeXt` 8-View `D4` TTA (`sub_r3a_ens_conservative.csv`) | — | **`0.77398`** | `0.71801` |
| `DINOv2-Clean560` (LoveDA-free `20,547` tiles + 3px-masked target DACS) | **`0.92423`** | — | — |
| `Swin-Clean512` (LoveDA-free `20,547` tiles + 4-Teacher `1:1`-tiled DACS) | `0.91360` | — | — |
| 5-Checkpoint `1:1`-Tiled + Cross-Family Shadow Gate (`sub_r4c_peak_t26_rarerec.csv`) | — | `0.77030` | `0.74057` |
| `DINOv2`-Dominant 3-Scale + `1:1`-Tiled + Shadow Gate (`sub_r4d_pareto_t38.csv`) | — | `0.76507` | **`0.74096`** |

## Pretrained Checkpoints & Contiguous Dataset Shards (`v1.0.0`)

All five trained FP16-EMA checkpoints (`956.6 MB` total) and the complete `38,061`-tile (`35,924` train + `2,137` scene-disjoint validation, `4.39 GB` total) contiguous binary shard dataset are published under [**GitHub Release `v1.0.0`**](../../releases/tag/v1.0.0).

```bash
# Download all 5 model checkpoints into ./checkpoints (~957 MB)
python scripts/download_assets.py --checkpoints

# Download the 38,061-tile contiguous training/validation dataset into ./gc_shards (~4.39 GB)
python scripts/download_assets.py --dataset

# Or fetch everything at once
python scripts/download_assets.py --all
```

| Release Asset | Size | Description |
| :--- | :---: | :--- |
| `best_dinov2_clean560.pt` | `185.13 MB` | `DINOv2-ViT-B/14-Reg4` DPT (`560x560`), refined on `20,547` full-canopy tiles + target DACS (`0.92423` val Dice) |
| `best_dinov2_base_dpt.pt` | `185.13 MB` | `DINOv2-ViT-B/14-Reg4` DPT (`518x518`), trained on `35,924` multi-source tiles (`0.91859` val Dice) |
| `best_swin_clean512.pt` | `194.98 MB` | `Swin-Base` Edge-UPerNet (`512x512`), refined on `20,547` full-canopy tiles + 4-teacher DACS (`0.91360` val Dice) |
| `best_swin_base.pt` | `194.98 MB` | `Swin-Base` Edge-UPerNet (`512x512`), trained on `35,924` multi-source tiles (`0.90959` val Dice) |
| `best_convnext_base.pt` | `196.36 MB` | `ConvNeXt-Base` Edge-UPerNet (`512x512`), trained on `35,924` multi-source tiles (`0.90672` val Dice) |
| `index.json` | `22.54 MB` | Byte-offset manifest for `35,924` train tiles and `2,137` scene-disjoint validation tiles |
| `shard_0.bin` .. `shard_3.bin` | `4,366.35 MB` | Four `~1.09 GB` contiguous JPEG (Q=95 RGB) + lossless PNG (4-class mask) binary shards read via `os.pread` |
| `target_lab_stats.json` | `0.02 MB` | Target-domain CIE-LAB chrominance statistics used by GPU `3x3` color-transfer augmentation |

## Systems & Operator Architecture

### 1. Custom Triton Kernels (`src/ops/triton_seg_ops.py`)
All four Triton kernels compile with zero register spills (`n_spills=0`) on Turing (`sm_75`) and Ada (`sm_89`):
- `_u8_nhwc_to_fp16_cl_norm_color_kernel`: Transfers compact `uint8 NHWC` batches over PCIe (`4x` smaller than `float32 NCHW`) and fuses `channels_last` layout transposition, per-image `3x3` target-LAB color affine transformation, and ImageNet normalization in a single pass. On `Tesla T4` (`B=8`, PyTorch 2.11 CUDA profiler), H2D transfer time drops from `8.95 ms` to `0.78 ms` (`11.5x` reduction) and end-to-end step time drops from `1137.87 ms` to `942.11 ms` (`reports/phase1_profiler_report.json`).
- `_fused_ce_dice_fwd_kernel` & `_fused_ce_dice_bwd_kernel`: Computes weighted Focal/Cross-Entropy and DDP-synchronized global asymmetric Soft-Tversky/Dice without materializing intermediate `(B, C, H, W)` probability tensors, saving only per-pixel FP32 `Log-Sum-Exp` (`LSE`) for exact analytic backward gradients.
- `_fused_argmax_cm_kernel`: Accumulates `int64` `4x4` confusion matrices on device with zero intermediate allocations or host stream syncs.
- `lovasz_softmax_loss`: Computes vectorized Lovasz-Softmax directly at native `1/2` decoder resolution (`256x256` / `259x259`) prior to final bilinear upsampling.

### 2. Raw-RGB Dataset Hygiene & Contiguous Sharding (`src/data/datasets_cloud.py`)
Merging `OpenEarthMap` (`10,161` tiles), `LandCover.ai` (`10,062` tiles), `LoveDA` (`15,377` tiles), and `ISPRS Potsdam` (`324` tiles) yields `35,924` unique training tiles and `2,137` scene-disjoint validation tiles (`reports/shard_cache_report.json`):
- `sanitize_and_map_parent` enforces path/token exclusion (`mask, label, overlay, vis, color_mask, anno, gt`), strips alpha channels, splits side-by-side `[RGB | Mask]` pairs when detected, quarantines baked-in chromatic polygon overlays (`17,590 / 17,590` parent orthophotos verified pure raw RGB; `0` `dHash64` collisions against competition images), and sets `LoveDA`'s unlabeled vegetation pixels to `ignore_index=255`.
- `prepare_contiguous_shards` uses `spawn` multiprocessing with `cv2.setNumThreads(1)` to pack tiles into four sequential `.bin` files read via thread-safe `os.pread`, eliminating FUSE small-file random-I/O bottlenecks.

![Raw RGB vs Separate Mask Purity Audit](assets/recon_pure_rgb_vs_mask.png)

### 3. Taxonomy Refinement & Native `1:1` Sliding-Window Tiling (`src/engine/infer_calibrate.py`)
- **Full-Canopy Specialist Fine-Tuning**: `LoveDA` leaves dark/scattered trees unlabeled inside background regions, suppressing dense conifer recall in Southwestern US semi-arid forest scenes. Fine-tuning `DINOv2-Clean560` and `Swin-Clean512` exclusively on the `20,547` full-canopy `OpenEarthMap + LandCover.ai + ISPRS` tiles plus 100 3px-boundary-masked target `VAL` consensus pseudo-labels lifts clean validation macro-Dice to `0.92423` and restores contiguous pine/conifer canopies.

![Clean560 Dark Conifer Recovery](assets/visual_audit_r3c_clean560.png)

- **Native `1:1` GSD Mosaic Tiling & Cross-Family Shadow Gate**: Test images span mixed native resolutions from `437x501` up to `23` large `1005x1005` mosaics (`~4.04x` pixel weight per mosaic in global Dice). `predict_probs_tiled_1to1_gpu` runs `2x2` overlapping native-resolution windows blended with raised-cosine weights alongside a `0.28` global context branch, eliminating `2x` downsampling hillside hallucinations while gating out border-tree/rock shadow false-positive water via cross-family (`DINOv2` + `Swin`) minimum consensus.

![1:1 Sliding-Window Tiling & Cross-Family Shadow Gate](assets/visual_audit_r4a_tiled_4family.png)

## Repository Layout

```text
.
├── assets/                          # Sanitized visual audit figures
├── reports/                         # Cloud & local silicon benchmark JSON reports
├── scripts/
│   ├── download_assets.py           # Fetch 5 checkpoints & 4 dataset shards from Release v1.0.0
│   ├── build_shards_cache.py        # Build 4 contiguous binary shards from raw aerial datasets
│   ├── phase1_recon_probe.py        # Purity audit, Triton profiler & C-vs-F RLE order verification
│   ├── phase2_train_job.py          # Two-Stage DDP AMP + EMA trainer entry point
│   ├── round3b_clean560_dacs_bayes.py
│   ├── round4a_tiled_4family.py
│   ├── round4b_swin_clean_5ckpt.py
│   ├── round4c_5ckpt_peak_sprint.py # 5-checkpoint balanced 1:1-tiled inference
│   ├── round4d_dino_dominant_tiled.py
│   └── kaggle_cloud_runner.py       # Self-contained Kaggle Cloud kernel runner
└── src/
    ├── data/datasets_cloud.py       # 4-layer purity guard & os.pread shard Dataset
    ├── engine/train_ddp.py          # Two-Stage DDP trainer & dynamic-warmup ModelEMA
    ├── engine/infer_calibrate.py    # Batched 8-view D4 TTA & 1:1 cosine-blended tiling
    ├── models/architectures.py      # ConvNeXtUPerNet, DINOv2Reg4DPT, SwinUPerNet
    └── ops/
        ├── triton_seg_ops.py        # Zero-spill Triton preprocess, CE+Tversky & confusion matrix kernels
        ├── gpu_aug.py               # GPU batch D4, affine zoom, ClassMix & LAB color transfer
        └── fast_rle.py              # Compiled C (ctypes) single-pass multiclass RLE encoder
```

## Reproduction

### Environment
```bash
pip install -r requirements.txt
```

### Training from Contiguous Shards
Place `gc_shards/` (`index.json`, `shard_0.bin`..`shard_3.bin`) under `/kaggle/input/gc-shards-v1/gc_shards` or pass `--work-dir` pointing to the parent directory:
```bash
# Single-node 2-GPU DDP training (effective batch size 32)
torchrun --nproc_per_node=2 scripts/phase2_train_job.py \
  --arch dinov2_base_dpt --epochs 5 --stage1-epochs 3 \
  --batch-size 8 --grad-accum 2 --lr 3e-4
```
On a single `8 GB` GPU (e.g., `RTX 4060 Laptop GPU`, `BF16 AMP + TF32 + Triton`), use `--batch-size 4 --grad-accum 4` (`14.1–17.6 img/s`, `4.7–7.4 GiB` peak VRAM; `3.0–3.7 hours` per 5-epoch `35,924`-tile run, see `reports/local_rtx4060_benchmark.json`).

## License

Released under the [MIT License](LICENSE).
