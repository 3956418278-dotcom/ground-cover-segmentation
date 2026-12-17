"""Cloud dataset discovery, contiguous binary sharding, schema inspection, and fast pread loader."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import glob
import json
import multiprocessing as mp
import os
import random
import shutil
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
cv2.setNumThreads(1)
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler, WeightedRandomSampler


COMP_SLUG = "ground-cover-segmentation-challenge-by-duality-ai-lunate-ai"
IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
DEFAULT_TARGET_LAB_MEAN = (78.2, 125.8, 131.6)
DEFAULT_TARGET_LAB_STD = (34.0, 2.7, 4.4)


def discover_input_mounts(input_root: str = "/kaggle/input") -> Dict[str, Optional[str]]:
    """Locate competition and external dataset directories under /kaggle/input."""
    mounts: Dict[str, Optional[str]] = {
        "val_dir": None,
        "test_dir": None,
        "landcoverai": None,
        "openearthmap": None,
        "loveda": None,
        "isprs": None,
    }
    if not os.path.isdir(input_root):
        return mounts

    for root, dirs, files in os.walk(input_root):
        norm = root.replace("\\", "/")
        if mounts["val_dir"] is None and "Allowed_in_the_VAL_folder_ONLY" in norm:
            if any(f.endswith(".png") for f in files):
                mounts["val_dir"] = root
        if mounts["test_dir"] is None and ("testing_images/Color_Images" in norm or norm.endswith("/Color_Images")):
            if any(f.endswith(".png") for f in files):
                mounts["test_dir"] = root

    # Search both legacy /kaggle/input/<slug> and modern /kaggle/input/datasets/<owner>/<slug>
    candidate_dirs: List[str] = []
    for entry in sorted(os.listdir(input_root)):
        full = os.path.join(input_root, entry)
        if not os.path.isdir(full):
            continue
        if entry == "datasets":
            for owner in sorted(os.listdir(full)):
                owner_dir = os.path.join(full, owner)
                if os.path.isdir(owner_dir):
                    for ds_slug in sorted(os.listdir(owner_dir)):
                        ds_dir = os.path.join(owner_dir, ds_slug)
                        if os.path.isdir(ds_dir):
                            candidate_dirs.append(ds_dir)
        elif entry != "competitions":
            candidate_dirs.append(full)

    # Check openearthmap BEFORE land-cover/landcover (e.g. global-land-cover-mapping-openearthmap)
    for full in candidate_dirs:
        low = os.path.basename(full).lower()
        if "openearthmap" in low:
            mounts["openearthmap"] = full
        elif "loveda" in low:
            mounts["loveda"] = full
        elif "isprs" in low or "urban-segmentation" in low:
            mounts["isprs"] = full
        elif "landcover" in low or "land-cover" in low:
            mounts["landcoverai"] = full
    return mounts


def _sample_mask_stats(mask_paths: List[str], n: int = 8) -> List[Dict]:
    """Inspect shape, dtype, channels, and unique values of sample masks."""
    out = []
    for p in mask_paths[:n]:
        m = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if m is None:
            continue
        info = {"path": p, "shape": list(m.shape), "dtype": str(m.dtype)}
        if m.ndim == 2:
            vals, cnts = np.unique(m, return_counts=True)
            info["unique"] = {int(v): int(c) for v, c in zip(vals[:20], cnts[:20])}
        else:
            flat = m.reshape(-1, m.shape[2])
            uniq = np.unique(flat, axis=0)
            info["unique_bgr"] = [u.tolist() for u in uniq[:12]]
        out.append(info)
    return out


def inspect_all_mounts(input_root: str = "/kaggle/input") -> Dict:
    """Return directory trees and sample mask schemas for all mounted datasets."""
    mounts = discover_input_mounts(input_root)
    report: Dict[str, Dict] = {"mounts": mounts, "datasets": {}}
    for key in ["landcoverai", "openearthmap", "loveda", "isprs"]:
        base = mounts.get(key)
        if not base:
            continue
        subdirs: Dict[str, int] = {}
        sample_masks: List[str] = []
        sample_imgs: List[str] = []
        for root, _, files in os.walk(base):
            rel = os.path.relpath(root, base)
            img_or_mask = [f for f in files if f.lower().endswith(IMG_EXTS)]
            if img_or_mask:
                subdirs[rel] = len(img_or_mask)
                low_rel = rel.lower()
                if any(k in low_rel for k in ("label", "mask", "masks_png")):
                    for f in sorted(img_or_mask)[:4]:
                        sample_masks.append(os.path.join(root, f))
                elif any(k in low_rel for k in ("image", "images_png")):
                    for f in sorted(img_or_mask)[:3]:
                        sample_imgs.append(os.path.join(root, f))
        report["datasets"][key] = {
            "subdirs": dict(sorted(subdirs.items())),
            "sample_imgs": sample_imgs[:6],
            "sample_masks": _sample_mask_stats(sample_masks, n=6),
        }
    return report


def map_raw_mask(raw: np.ndarray, dataset_name: str) -> np.ndarray:
    """Map dataset-specific raw mask (2D integer or 3D BGR) to {0:other, 1:buildings, 2:water, 3:trees, 255:ignore}."""
    if raw.ndim == 3:
        if raw.shape[2] >= 3:
            raw = raw[:, :, :3]
        # Handle 3-channel masks (either replicated gray or RGB palette)
        if np.array_equal(raw[:, :, 0], raw[:, :, 1]) and np.array_equal(raw[:, :, 0], raw[:, :, 2]):
            raw = raw[:, :, 0]
        else:
            b, g, r = raw[:, :, 0], raw[:, :, 1], raw[:, :, 2]
            out = np.zeros(raw.shape[:2], dtype=np.uint8)
            if dataset_name == "isprs":
                # Potsdam BGR: Building=(255,0,0), Tree=(0,255,0)
                out[(b > 128) & (g < 128) & (r < 128)] = 1
                out[(b < 128) & (g > 128) & (r < 128)] = 3
                return out
            # OpenEarthMap RGB palette (cv2 BGR):
            # Nodata      RGB(0,0,0)     -> ignore (255)
            # Bareland    RGB(128,0,0)   -> 0
            # Rangeland   RGB(0,255,36)  -> 0  (bright green; must NOT map to trees!)
            # Developed   RGB(148,148,148) -> 0
            # Road        RGB(255,255,255) -> 0
            # Tree        RGB(34,97,38)  -> 3
            # Water       RGB(0,69,255)  -> 2
            # Agriculture RGB(75,181,73) -> 0
            # Building    RGB(222,31,7)  -> 1
            out[(r < 12) & (g < 12) & (b < 12)] = 255
            out[(r > 185) & (g < 65) & (b < 50)] = 1
            out[(b > 190) & (r < 60) & (g < 120)] = 2
            out[(r > 10) & (r < 62) & (g > 70) & (g < 130) & (b > 12) & (b < 68)] = 3
            return out

    out = np.zeros(raw.shape[:2], dtype=np.uint8)
    if dataset_name == "landcoverai":
        # 0:bg->0, 1:building->1, 2:woodland->3, 3:water->2, 4:road->0
        lut = np.zeros(256, dtype=np.uint8)
        lut[1] = 1
        lut[2] = 3
        lut[3] = 2
        return lut[raw.astype(np.uint8)]
    if dataset_name == "openearthmap":
        # 0:nodata->255, 1:bareland->0, 2:rangeland->0, 3:developed->0, 4:road->0,
        # 5:tree->3, 6:water->2, 7:agriculture->0, 8:building->1
        lut = np.zeros(256, dtype=np.uint8)
        lut[0] = 255
        lut[5] = 3
        lut[6] = 2
        lut[8] = 1
        return lut[raw.astype(np.uint8)]
    if dataset_name == "loveda":
        # 0:nodata->255, 1:bg->0, 2:building->1, 3:road->0, 4:water->2, 5:barren->0, 6:forest->3, 7:agri->0
        lut = np.zeros(256, dtype=np.uint8)
        lut[0] = 255
        lut[2] = 1
        lut[4] = 2
        lut[6] = 3
        return lut[raw.astype(np.uint8)]
    return out


def compute_dhash64(img_bgr: np.ndarray) -> int:
    """Compute 64-bit difference hash for anti-leakage deduplication."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = diff.reshape(-1)
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def compute_target_lab_stats(val_dir: Optional[str], test_dir: Optional[str]) -> Dict:
    """Measure CIE-LAB channel mean/std across target-domain real aerial imagery."""
    paths = []
    if val_dir and os.path.isdir(val_dir):
        paths.extend(sorted(glob.glob(os.path.join(val_dir, "*.png"))))
    val_labs = []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            continue
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        val_labs.append((lab.mean(axis=(0, 1)).tolist(), lab.std(axis=(0, 1)).tolist()))

    test_paths = []
    if test_dir and os.path.isdir(test_dir):
        test_paths.extend(sorted(glob.glob(os.path.join(test_dir, "*.png"))))
    test_means = []
    for p in test_paths[:200]:
        img = cv2.imread(p)
        if img is None:
            continue
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        test_means.append(lab.mean(axis=(0, 1)).tolist())

    all_means = [x[0] for x in val_labs]
    all_stds = [x[1] for x in val_labs]
    return {
        "n_val": len(val_labs),
        "n_test_total": len(test_paths),
        "val_lab_samples": val_labs,
        "val_lab_mean": np.mean(all_means, axis=0).tolist() if all_means else list(DEFAULT_TARGET_LAB_MEAN),
        "val_lab_std": np.mean(all_stds, axis=0).tolist() if all_stds else list(DEFAULT_TARGET_LAB_STD),
        "test_lab_mean_200": np.mean(test_means, axis=0).tolist() if test_means else list(DEFAULT_TARGET_LAB_MEAN),
    }


def compute_spectral_similarity(
    img_bgr: np.ndarray,
    ref_mean: Sequence[float] = DEFAULT_TARGET_LAB_MEAN,
    ref_std: Sequence[float] = DEFAULT_TARGET_LAB_STD,
) -> float:
    """Compute target-domain spectral similarity score dom_sim in (0, 1] using subsampled CIE-LAB stats."""
    sub = img_bgr[::4, ::4] if (img_bgr.shape[0] >= 16 and img_bgr.shape[1] >= 16) else img_bgr
    lab = cv2.cvtColor(sub, cv2.COLOR_BGR2LAB).astype(np.float32)
    m = lab.mean(axis=(0, 1))
    s = lab.std(axis=(0, 1))
    d2 = (
        ((float(m[0]) - float(ref_mean[0])) / 35.0) ** 2
        + ((float(m[1]) - float(ref_mean[1])) / 6.0) ** 2
        + ((float(m[2]) - float(ref_mean[2])) / 8.0) ** 2
        + ((float(s[1]) - float(ref_std[1])) / 5.0) ** 2
        + ((float(s[2]) - float(ref_std[2])) / 6.0) ** 2
    )
    return float(np.exp(-0.25 * d2))


def _collect_landcoverai(base: str) -> List[Dict]:
    records = []
    for split in ("train", "val", "test"):
        img_dir = os.path.join(base, "images", split)
        lbl_dir = os.path.join(base, "labels", split)
        if not (os.path.isdir(img_dir) and os.path.isdir(lbl_dir)):
            continue
        lbl_map = {}
        for fn in os.listdir(lbl_dir):
            if fn.endswith("_m.png"):
                lbl_map[fn[:-6]] = os.path.join(lbl_dir, fn)
            elif fn.lower().endswith(IMG_EXTS):
                lbl_map[os.path.splitext(fn)[0]] = os.path.join(lbl_dir, fn)
        for fn in sorted(os.listdir(img_dir)):
            if not fn.lower().endswith(IMG_EXTS):
                continue
            stem = os.path.splitext(fn)[0]
            mp = lbl_map.get(stem)
            if not mp:
                continue
            scene_id = "lcai_" + stem.rsplit("_", 1)[0]
            records.append({
                "dataset": "landcoverai",
                "img_path": os.path.join(img_dir, fn),
                "mask_path": mp,
                "x0": 0,
                "y0": 0,
                "crop_size": 512,
                "scene_id": scene_id,
            })
    return records


def _collect_openearthmap(base: str) -> List[Dict]:
    """Collect OpenEarthMap (image, label) pairs across flat-split and regional directory layouts."""
    records: List[Dict] = []
    seen_pairs = set()
    generic_parents = {"images", "image", "train", "val", "data", "openearthmap", "openearthmap_wo_xbd", os.path.basename(base).lower()}

    for root, _, files in os.walk(base):
        norm = root.replace("\\", "/")
        low_norm = norm.lower()
        if "/test/" in low_norm or low_norm.endswith("/test"):
            continue
        img_files = sorted(f for f in files if f.lower().endswith(IMG_EXTS))
        if not img_files:
            continue

        bn = os.path.basename(root).lower()
        parent = os.path.dirname(root)
        parent_bn = os.path.basename(parent).lower()

        lbl_dir: Optional[str] = None
        region_hint: Optional[str] = None

        # Layout A: .../images/{train,val} paired with .../labels/{train,val}
        if bn in ("train", "val") and parent_bn in ("images", "image"):
            grandparent = os.path.dirname(parent)
            for cand_name in ("labels", "masks", "label", "mask"):
                cand = os.path.join(grandparent, cand_name, os.path.basename(root))
                if os.path.isdir(cand):
                    lbl_dir = cand
                    break
        # Layout B & C: .../<region>/images or .../<split>/images paired with sibling labels/masks
        elif bn in ("images", "image", "imgs"):
            for cand_name in ("labels", "masks", "label", "mask"):
                cand = os.path.join(parent, cand_name)
                if os.path.isdir(cand):
                    lbl_dir = cand
                    break
            if parent_bn not in generic_parents:
                region_hint = parent_bn

        if not lbl_dir:
            continue

        lbl_files = {
            os.path.splitext(f)[0]: os.path.join(lbl_dir, f)
            for f in os.listdir(lbl_dir)
            if f.lower().endswith(IMG_EXTS)
        }
        for fn in img_files:
            stem = os.path.splitext(fn)[0]
            mp = lbl_files.get(stem)
            if not mp:
                continue
            img_path = os.path.join(root, fn)
            pair_key = (img_path, mp)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            region = region_hint if region_hint else stem.rsplit("_", 1)[0]
            scene_id = f"oem_{region}"
            for y0 in (0, 512):
                for x0 in (0, 512):
                    records.append({
                        "dataset": "openearthmap",
                        "img_path": img_path,
                        "mask_path": mp,
                        "x0": x0,
                        "y0": y0,
                        "crop_size": 512,
                        "scene_id": scene_id,
                    })
    return records


def _collect_loveda(base: str) -> List[Dict]:
    records = []
    # LoveDA may be extracted as Train/Train/{Rural,Urban} or Train/{Rural,Urban}
    for root, dirs, files in os.walk(base):
        norm = root.replace("\\", "/")
        if "/Test/" in norm or norm.endswith("/Test"):
            continue
        if norm.endswith("/images_png"):
            parent = os.path.dirname(root)
            mask_dir = os.path.join(parent, "masks_png")
            if not os.path.isdir(mask_dir):
                continue
            domain = "urban" if "urban" in norm.lower() else "rural"
            mask_set = set(os.listdir(mask_dir))
            for fn in sorted(files):
                if fn not in mask_set:
                    continue
                stem = os.path.splitext(fn)[0]
                img_path = os.path.join(root, fn)
                mp = os.path.join(mask_dir, fn)
                scene_id = f"loveda_{domain}_{stem}"
                for y0 in (0, 512):
                    for x0 in (0, 512):
                        records.append({
                            "dataset": "loveda",
                            "img_path": img_path,
                            "mask_path": mp,
                            "x0": x0,
                            "y0": y0,
                            "crop_size": 512,
                            "scene_id": scene_id,
                        })
    return records


FORBIDDEN_IMG_TOKENS = ("mask", "label", "overlay", "blend", "color_mask", "_m.", "_gt", "anno", "pred_vis")


def sanitize_and_map_parent(
    img_bgr: np.ndarray,
    m_raw: np.ndarray,
    img_path: str,
    mask_path: str,
    dataset_name: str,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    """Enforce raw-RGB purity (zero baked-in annotations/overlays) and dataset-specific mask hygiene."""
    if os.path.abspath(img_path) == os.path.abspath(mask_path):
        return None, None, "identical_img_mask_path"
    low_name = os.path.basename(img_path).lower()
    low_dir = os.path.basename(os.path.dirname(img_path)).lower()
    if any(tok in low_name for tok in FORBIDDEN_IMG_TOKENS) or any(tok in low_dir for tok in ("masks", "labels", "masks_png", "overlay")):
        return None, None, "forbidden_annotation_path"

    # Strip any extra alpha/NIR/label channel; strictly keep 3-channel BGR photo
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    elif img_bgr.ndim == 3 and img_bgr.shape[2] > 3:
        img_bgr = img_bgr[:, :, :3]

    mh, mw = m_raw.shape[:2]
    ih, iw = img_bgr.shape[:2]

    # Auto-split side-by-side [RGB | Mask] concatenated images if encountered
    if iw == 2 * mw and ih == mh:
        img_bgr = img_bgr[:, :mw]
        ih, iw = img_bgr.shape[:2]

    if ih != mh or iw != mw:
        img_bgr = cv2.resize(img_bgr, (mw, mh), interpolation=cv2.INTER_LINEAR)

    # Detect unnatural flat digital annotation fills/strokes (constant-RGB 2x2 high-chroma blocks)
    sub = img_bgr[::2, ::2]
    mx = sub.max(axis=2)
    mn = sub.min(axis=2)
    high_chroma = (mx.astype(np.int16) - mn.astype(np.int16)) >= 140
    same_h = (sub[:-1, :-1] == sub[:-1, 1:]).all(axis=2)
    same_v = (sub[:-1, :-1] == sub[1:, :-1]).all(axis=2)
    flat_digital = high_chroma[:-1, :-1] & same_h & same_v
    if float(flat_digital.mean()) > 0.025:
        return None, None, "quarantined_digital_annotation_overlay"

    mapped = map_raw_mask(m_raw, dataset_name)

    # LoveDA hygiene: raw IDs 1 (background) and 7 (agriculture) leave scattered village/roadside
    # trees unlabeled. Mask green textured tree canopies inside {1, 7} to ignore_index=255.
    if dataset_name == "loveda" and m_raw.ndim == 2:
        ambig = (m_raw == 1) | (m_raw == 7)
        if np.any(ambig):
            b_i = img_bgr[:, :, 0].astype(np.int16)
            g_i = img_bgr[:, :, 1].astype(np.int16)
            r_i = img_bgr[:, :, 2].astype(np.int16)
            exg = 2 * g_i - r_i - b_i
            gray = img_bgr[:, :, 1]
            blur = cv2.blur(gray, (5, 5))
            tex = np.abs(gray.astype(np.int16) - blur.astype(np.int16))
            unlabeled_canopy = ambig & (exg >= 18) & (g_i >= r_i + 6) & (tex >= 5)
            mapped = np.where(unlabeled_canopy, np.uint8(255), mapped)

    return img_bgr, mapped, "ok"


def _collect_isprs(base: str) -> List[Dict]:
    """Collect ISPRS Potsdam 6000x6000 5cm RGB orthophotos (downsampled 4x to 1536x1536 ~20cm GSD -> 3x3 tiles)."""
    records: List[Dict] = []
    img_dir = os.path.join(base, "Potsdam", "Images")
    lbl_dir = os.path.join(base, "Potsdam", "Labels")
    if not (os.path.isdir(img_dir) and os.path.isdir(lbl_dir)):
        return records
    lbl_map = {}
    for fn in os.listdir(lbl_dir):
        if fn.lower().endswith(IMG_EXTS):
            key = fn.replace("_label", "").rsplit(".", 1)[0].replace("_RGB", "")
            lbl_map[key] = os.path.join(lbl_dir, fn)
    for fn in sorted(os.listdir(img_dir)):
        if not fn.lower().endswith(IMG_EXTS):
            continue
        key = fn.rsplit(".", 1)[0].replace("_RGB", "")
        mp = lbl_map.get(key)
        if not mp:
            continue
        scene_id = f"isprs_{key}"
        img_p = os.path.join(img_dir, fn)
        for y0 in (0, 512, 1024):
            for x0 in (0, 512, 1024):
                records.append({
                    "dataset": "isprs",
                    "img_path": img_p,
                    "mask_path": mp,
                    "x0": x0,
                    "y0": y0,
                    "crop_size": 512,
                    "resize_parent": 1536,
                    "scene_id": scene_id,
                })
    return records


def _collect_all_raw_records(mounts: Dict[str, Optional[str]]) -> List[Dict]:
    raw_records: List[Dict] = []
    if mounts.get("landcoverai"):
        raw_records.extend(_collect_landcoverai(mounts["landcoverai"]))
    if mounts.get("openearthmap"):
        raw_records.extend(_collect_openearthmap(mounts["openearthmap"]))
    if mounts.get("loveda"):
        raw_records.extend(_collect_loveda(mounts["loveda"]))
    if mounts.get("isprs"):
        raw_records.extend(_collect_isprs(mounts["isprs"]))
    return raw_records


def _split_scene_disjoint(
    valid_records: List[Dict],
    val_ratio: float,
    seed: int,
) -> Tuple[List[Dict], List[Dict]]:
    scene_groups: Dict[str, List[Dict]] = {}
    for r in valid_records:
        scene_groups.setdefault(r["scene_id"], []).append(r)

    rng = random.Random(seed)
    scenes_by_ds: Dict[str, List[str]] = {}
    for sid, items in scene_groups.items():
        scenes_by_ds.setdefault(items[0]["dataset"], []).append(sid)

    val_scenes = set()
    for _, sids in sorted(scenes_by_ds.items()):
        sids_sorted = sorted(sids)
        rng.shuffle(sids_sorted)
        n_val = max(1, int(len(sids_sorted) * val_ratio)) if len(sids_sorted) > 1 else 0
        val_scenes.update(sids_sorted[:n_val])

    train_recs, val_recs = [], []
    for r in valid_records:
        (val_recs if r["scene_id"] in val_scenes else train_recs).append(r)
    return train_recs, val_recs


def _summarize_split(
    raw_count: int,
    valid_count: int,
    train_recs: List[Dict],
    val_recs: List[Dict],
) -> Dict:
    ds_counts: Dict[str, int] = {}
    val_ds_counts: Dict[str, int] = {}
    pix_totals = [0, 0, 0, 0]
    dom_sims: List[float] = []
    for r in train_recs:
        ds_counts[r["dataset"]] = ds_counts.get(r["dataset"], 0) + 1
        pix_totals[0] += r["c0"]
        pix_totals[1] += r["c1"]
        pix_totals[2] += r["c2"]
        pix_totals[3] += r["c3"]
        if "dom_sim" in r:
            dom_sims.append(float(r["dom_sim"]))
    for r in val_recs:
        val_ds_counts[r["dataset"]] = val_ds_counts.get(r["dataset"], 0) + 1

    tot_p = max(1, sum(pix_totals))
    summary = {
        "n_raw": raw_count,
        "n_valid": valid_count,
        "n_unique_train": len(train_recs),
        "n_train": len(train_recs),
        "n_val": len(val_recs),
        "train_by_dataset": ds_counts,
        "val_by_dataset": val_ds_counts,
        "train_pixel_frac": [p / tot_p for p in pix_totals],
        "train_has_buildings": sum(r["has_b"] for r in train_recs),
        "train_has_water": sum(r["has_w"] for r in train_recs),
        "train_has_trees": sum(r["has_t"] for r in train_recs),
    }
    if dom_sims:
        summary["train_dom_sim_mean"] = round(float(np.mean(dom_sims)), 4)
    return summary


def _build_single_shard(
    args: Tuple[int, str, List[Tuple[str, str, str, List[Dict]]], Tuple[float, float, float], Tuple[float, float, float]],
) -> Tuple[List[Dict], int, Dict[str, int]]:
    """ProcessPool worker: sanitize raw RGB, decode each parent once, remap mask once, write shard bytes."""
    shard_id, shard_path, parent_items, ref_mean, ref_std = args
    cv2.setNumThreads(1)

    tmp_path = shard_path + ".tmp"
    records: List[Dict] = []
    cur_off = 0
    jpg_params = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
    purity_counts: Dict[str, int] = {"parents_checked": 0, "parents_pure": 0, "parents_quarantined": 0}

    with open(tmp_path, "wb", buffering=4 * 1024 * 1024) as fh:
        for ds_name, img_p, msk_p, tiles in parent_items:
            purity_counts["parents_checked"] += 1
            img_bgr = cv2.imread(img_p, cv2.IMREAD_COLOR)
            m_raw = cv2.imread(msk_p, cv2.IMREAD_UNCHANGED)
            if img_bgr is None or m_raw is None:
                continue

            rp = tiles[0].get("resize_parent")
            if rp:
                img_bgr = cv2.resize(img_bgr, (int(rp), int(rp)), interpolation=cv2.INTER_AREA)
                m_raw = cv2.resize(m_raw, (int(rp), int(rp)), interpolation=cv2.INTER_NEAREST)

            img_bgr, mapped_full, status = sanitize_and_map_parent(img_bgr, m_raw, img_p, msk_p, ds_name)
            if img_bgr is None or mapped_full is None:
                purity_counts["parents_quarantined"] += 1
                purity_counts[status] = purity_counts.get(status, 0) + 1
                continue
            purity_counts["parents_pure"] += 1

            h, w = mapped_full.shape[:2]
            cs_req = int(tiles[0]["crop_size"])
            if h < cs_req or w < cs_req:
                if min(h, w) >= 384:
                    nh, nw = max(h, cs_req), max(w, cs_req)
                    img_bgr = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
                    mapped_full = cv2.resize(mapped_full, (nw, nh), interpolation=cv2.INTER_NEAREST)
                    h, w = nh, nw
                else:
                    continue

            seen_coords = set()
            for r in tiles:
                cs = int(r["crop_size"])
                x0 = max(0, min(int(r["x0"]), w - cs))
                y0 = max(0, min(int(r["y0"]), h - cs))
                if (x0, y0) in seen_coords:
                    continue
                seen_coords.add((x0, y0))

                mc = mapped_full[y0:y0 + cs, x0:x0 + cs]
                valid = mc < 4
                if float(valid.mean()) < 0.30:
                    continue

                ic = img_bgr[y0:y0 + cs, x0:x0 + cs]
                ok_i, jpg_buf = cv2.imencode(".jpg", ic, jpg_params)
                ok_m, png_buf = cv2.imencode(".png", np.ascontiguousarray(mc, dtype=np.uint8), [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
                if not (ok_i and ok_m):
                    continue
                img_bytes = jpg_buf.tobytes()
                msk_bytes = png_buf.tobytes()

                img_off = cur_off
                img_len = len(img_bytes)
                fh.write(img_bytes)
                cur_off += img_len

                msk_off = cur_off
                msk_len = len(msk_bytes)
                fh.write(msk_bytes)
                cur_off += msk_len

                pix_cnt = np.bincount(mc[valid].ravel(), minlength=4)
                dom_sim = compute_spectral_similarity(ic, ref_mean=ref_mean, ref_std=ref_std)

                records.append({
                    "dataset": ds_name,
                    "scene_id": r["scene_id"],
                    "crop_size": cs,
                    "img_path": img_p,
                    "mask_path": msk_p,
                    "x0": x0,
                    "y0": y0,
                    "shard_id": shard_id,
                    "shard_path": shard_path,
                    "img_off": img_off,
                    "img_len": img_len,
                    "msk_off": msk_off,
                    "msk_len": msk_len,
                    "mask_fmt": "png",
                    "c0": int(pix_cnt[0]),
                    "c1": int(pix_cnt[1]),
                    "c2": int(pix_cnt[2]),
                    "c3": int(pix_cnt[3]),
                    "has_b": int(pix_cnt[1] > 200),
                    "has_w": int(pix_cnt[2] > 200),
                    "has_t": int(pix_cnt[3] > 200),
                    "dom_sim": round(dom_sim, 4),
                })

    os.replace(tmp_path, shard_path)
    return records, cur_off, purity_counts


def _find_attached_prebuilt_shards(input_root: str = "/kaggle/input", num_shards: int = 4) -> Optional[str]:
    if not os.path.isdir(input_root):
        return None
    for root, _, files in os.walk(input_root):
        if "index.json" in files and all(f"shard_{s}.bin" in files for s in range(num_shards)):
            return root
    return None


def prepare_contiguous_shards(
    mounts: Dict[str, Optional[str]],
    shard_dir: str = "/tmp/gc_shards",
    val_ratio: float = 0.065,
    seed: int = 42,
    max_workers: int = 4,
    target_lab_stats: Optional[Dict] = None,
    num_shards: int = 4,
    max_parents_per_dataset: Optional[int] = None,
) -> Tuple[List[Dict], List[Dict], Dict]:
    """Decode each parent image/mask once across spawn-safe ProcessPoolExecutor into 4 contiguous binary shards."""
    index_path = os.path.join(shard_dir, "index.json")
    shard_paths = [os.path.join(shard_dir, f"shard_{s}.bin") for s in range(num_shards)]
    if os.path.exists(index_path) and all(os.path.exists(p) for p in shard_paths):
        with open(index_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        return cached["train_recs"], cached["val_recs"], cached["summary"]

    os.makedirs(shard_dir, exist_ok=True)

    # Fast path: reuse pre-built contiguous shards from an attached Kaggle kernel output (~4.5s sequential SSD copy)
    if max_parents_per_dataset is None:
        prebuilt_dir = _find_attached_prebuilt_shards("/kaggle/input", num_shards=num_shards)
        if prebuilt_dir and os.path.abspath(prebuilt_dir) != os.path.abspath(shard_dir):
            for s in range(num_shards):
                src_s = os.path.join(prebuilt_dir, f"shard_{s}.bin")
                dst_s = shard_paths[s]
                if not os.path.exists(dst_s):
                    shutil.copyfile(src_s, dst_s + ".tmp")
                    os.replace(dst_s + ".tmp", dst_s)
            with open(os.path.join(prebuilt_dir, "index.json"), "r", encoding="utf-8") as f:
                cached = json.load(f)
            for rec in cached["train_recs"]:
                rec["shard_path"] = shard_paths[int(rec["shard_id"])]
            for rec in cached["val_recs"]:
                rec["shard_path"] = shard_paths[int(rec["shard_id"])]
            cached["summary"]["reused_from"] = prebuilt_dir
            tmp_idx = index_path + ".tmp"
            with open(tmp_idx, "w", encoding="utf-8") as f:
                json.dump(cached, f)
            os.replace(tmp_idx, index_path)
            return cached["train_recs"], cached["val_recs"], cached["summary"]

    raw_records = _collect_all_raw_records(mounts)

    grouped_map: Dict[Tuple[str, str, str], List[Dict]] = {}
    for rec in raw_records:
        key = (rec["dataset"], rec["img_path"], rec["mask_path"])
        grouped_map.setdefault(key, []).append(rec)

    if max_parents_per_dataset is not None:
        by_ds_parents: Dict[str, List[Tuple[str, str, str, List[Dict]]]] = {}
        for k, v in sorted(grouped_map.items()):
            by_ds_parents.setdefault(k[0], []).append((k[0], k[1], k[2], v))
        parent_list = []
        for ds_k, items in sorted(by_ds_parents.items()):
            step = max(1, len(items) // max_parents_per_dataset)
            parent_list.extend(items[::step][:max_parents_per_dataset])
    else:
        parent_list = [(k[0], k[1], k[2], v) for k, v in sorted(grouped_map.items())]

    ref_mean = DEFAULT_TARGET_LAB_MEAN
    ref_std = DEFAULT_TARGET_LAB_STD
    if isinstance(target_lab_stats, dict):
        if target_lab_stats.get("val_lab_mean"):
            ref_mean = tuple(float(v) for v in target_lab_stats["val_lab_mean"][:3])
        if target_lab_stats.get("val_lab_std"):
            ref_std = tuple(float(v) for v in target_lab_stats["val_lab_std"][:3])

    worker_args = [
        (s, shard_paths[s], parent_list[s::num_shards], ref_mean, ref_std)
        for s in range(num_shards)
    ]

    valid_records: List[Dict] = []
    total_bytes = 0
    purity_agg: Dict[str, int] = {"parents_checked": 0, "parents_pure": 0, "parents_quarantined": 0}
    if max_workers <= 1:
        for wa in worker_args:
            recs, nbytes, pc = _build_single_shard(wa)
            valid_records.extend(recs)
            total_bytes += nbytes
            for k, v in pc.items():
                purity_agg[k] = purity_agg.get(k, 0) + v
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(max_workers, num_shards), mp_context=ctx) as ex:
            for recs, nbytes, pc in ex.map(_build_single_shard, worker_args):
                valid_records.extend(recs)
                total_bytes += nbytes
                for k, v in pc.items():
                    purity_agg[k] = purity_agg.get(k, 0) + v

    train_recs, val_recs = _split_scene_disjoint(valid_records, val_ratio=val_ratio, seed=seed)
    summary = _summarize_split(len(raw_records), len(valid_records), train_recs, val_recs)
    summary["shard_dir"] = shard_dir
    summary["num_shards"] = num_shards
    summary["total_shard_mb"] = round(total_bytes / (1024 ** 2), 2)
    summary["purity_audit"] = purity_agg

    tmp_index = index_path + ".tmp"
    with open(tmp_index, "w", encoding="utf-8") as f:
        json.dump({"train_recs": train_recs, "val_recs": val_recs, "summary": summary}, f)
    os.replace(tmp_index, index_path)
    return train_recs, val_recs, summary


def _pread_exact(fd: int, length: int, offset: int) -> bytes:
    """Read exactly `length` bytes at `offset` via thread-safe POSIX os.pread."""
    chunk = os.pread(fd, length, offset)
    if len(chunk) == length:
        return chunk
    parts = [chunk]
    rem = length - len(chunk)
    pos = offset + len(chunk)
    while rem > 0:
        nxt = os.pread(fd, rem, pos)
        if not nxt:
            break
        parts.append(nxt)
        rem -= len(nxt)
        pos += len(nxt)
    return b"".join(parts)


def load_tile_from_record(rec: Dict, fd_cache: Optional[Dict[str, int]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Load (RGB uint8, mask uint8) from contiguous shard, flat tile cache, or raw FUSE paths."""
    cs = int(rec.get("crop_size", 512))
    shard_path = rec.get("shard_path")
    if shard_path and "img_off" in rec:
        if fd_cache is not None:
            fd = fd_cache.get(shard_path)
            if fd is None:
                fd = os.open(shard_path, os.O_RDONLY)
                fd_cache[shard_path] = fd
            img_bytes = _pread_exact(fd, int(rec["img_len"]), int(rec["img_off"]))
            msk_bytes = _pread_exact(fd, int(rec["msk_len"]), int(rec["msk_off"]))
        else:
            fd = os.open(shard_path, os.O_RDONLY)
            try:
                img_bytes = _pread_exact(fd, int(rec["img_len"]), int(rec["img_off"]))
                msk_bytes = _pread_exact(fd, int(rec["msk_len"]), int(rec["msk_off"]))
            finally:
                os.close(fd)

        img_bgr = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        if rec.get("mask_fmt", "raw") == "raw":
            mask_c = np.frombuffer(msk_bytes, dtype=np.uint8).reshape(cs, cs).copy()
        else:
            mask_c = cv2.imdecode(np.frombuffer(msk_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        return img_rgb, mask_c

    if rec.get("cached_img") and rec.get("cached_mask"):
        img = cv2.imread(rec["cached_img"])
        mask_c = np.fromfile(rec["cached_mask"], dtype=np.uint8).reshape(cs, cs)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), mask_c

    img = cv2.imread(rec["img_path"])
    m_raw = cv2.imread(rec["mask_path"], cv2.IMREAD_UNCHANGED)
    x0, y0 = int(rec["x0"]), int(rec["y0"])
    img_c = img[y0:y0 + cs, x0:x0 + cs]
    mask_c = map_raw_mask(m_raw[y0:y0 + cs, x0:x0 + cs], rec["dataset"])
    return cv2.cvtColor(img_c, cv2.COLOR_BGR2RGB), mask_c


def _scan_tile_classes(rec: Dict) -> Optional[Dict]:
    """Read tile mask crop and record class presence + non-empty validity."""
    m_raw = cv2.imread(rec["mask_path"], cv2.IMREAD_UNCHANGED)
    if m_raw is None:
        return None
    h, w = m_raw.shape[:2]
    cs = rec["crop_size"]
    x0, y0 = rec["x0"], rec["y0"]
    if y0 + cs > h or x0 + cs > w:
        if h >= cs and w >= cs:
            x0 = max(0, min(x0, w - cs))
            y0 = max(0, min(y0, h - cs))
        else:
            x0, y0 = 0, 0
    crop = m_raw[y0:y0 + cs, x0:x0 + cs]
    mapped = map_raw_mask(crop, rec["dataset"])
    valid = mapped < 4
    if valid.mean() < 0.30:
        return None
    pix_cnt = np.bincount(mapped[valid].ravel(), minlength=4)
    out = dict(rec)
    out["x0"] = int(x0)
    out["y0"] = int(y0)
    out["c0"] = int(pix_cnt[0])
    out["c1"] = int(pix_cnt[1])
    out["c2"] = int(pix_cnt[2])
    out["c3"] = int(pix_cnt[3])
    out["has_b"] = int(pix_cnt[1] > 200)
    out["has_w"] = int(pix_cnt[2] > 200)
    out["has_t"] = int(pix_cnt[3] > 200)
    return out


def build_unified_manifest(
    mounts: Dict[str, Optional[str]],
    val_ratio: float = 0.065,
    seed: int = 42,
    max_workers: int = 8,
) -> Tuple[List[Dict], List[Dict], Dict]:
    """Build scene-disjoint train/val manifests across all mounted aerial datasets."""
    raw_records = _collect_all_raw_records(mounts)

    valid_records: List[Dict] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(_scan_tile_classes, raw_records, chunksize=64):
            if res is not None:
                valid_records.append(res)

    train_recs, val_recs = _split_scene_disjoint(valid_records, val_ratio=val_ratio, seed=seed)
    summary = _summarize_split(len(raw_records), len(valid_records), train_recs, val_recs)
    return train_recs, val_recs, summary


def prepare_fast_tile_cache(
    mounts: Dict[str, Optional[str]],
    cache_dir: str = "/tmp/gc_fast_tiles",
    val_ratio: float = 0.065,
    seed: int = 42,
    max_workers: int = 4,
) -> Tuple[List[Dict], List[Dict], Dict]:
    """Backward-compatible tile cache delegating to contiguous binary shards under cache_dir."""
    manifest_path = os.path.join(cache_dir, "manifest_cached.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        return cached["train_recs"], cached["val_recs"], cached["summary"]
    return prepare_contiguous_shards(
        mounts,
        shard_dir=cache_dir,
        val_ratio=val_ratio,
        seed=seed,
        max_workers=max_workers,
    )


def build_rare_object_bank(
    train_recs: List[Dict],
    max_crops: int = 600,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Pre-extract compact (RGB crop, binary mask) patches for Building/Water Copy-Paste."""
    rng = random.Random(seed)
    candidates = [r for r in train_recs if (r.get("has_b") or r.get("has_w"))]
    rng.shuffle(candidates)
    bank: List[Tuple[np.ndarray, np.ndarray]] = []
    fd_cache: Dict[str, int] = {}

    try:
        for r in candidates:
            if len(bank) >= max_crops:
                break
            cs = int(r.get("crop_size", 512))
            try:
                img_c, mask_c = load_tile_from_record(r, fd_cache=fd_cache)
            except Exception:
                continue
            for cls_id in (1, 2):
                ys, xs = np.where(mask_c == cls_id)
                if len(ys) < 300 or len(ys) > cs * cs * 0.45:
                    continue
                y1, y2 = int(ys.min()), int(ys.max()) + 1
                x1, x2 = int(xs.min()), int(xs.max()) + 1
                if (y2 - y1) < 24 or (x2 - x1) < 24:
                    continue
                patch_img = img_c[y1:y2, x1:x2].copy()
                patch_msk = np.where(mask_c[y1:y2, x1:x2] == cls_id, cls_id, 0).astype(np.uint8)
                bank.append((patch_img, patch_msk))
                if len(bank) >= max_crops:
                    break
    finally:
        for fd in fd_cache.values():
            try:
                os.close(fd)
            except OSError:
                pass
    return bank


def apply_reinhard_lab(img_rgb: np.ndarray, target_samples: List, strength: float = 0.7) -> np.ndarray:
    """Shift CIE-LAB mean/std partially toward a sampled real target image."""
    if not target_samples:
        return img_rgb
    tgt_mean, tgt_std = target_samples[random.randrange(len(target_samples))]
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    src_mean = lab.mean(axis=(0, 1))
    src_std = np.maximum(lab.std(axis=(0, 1)), 1.0)
    t_m = np.asarray(tgt_mean, dtype=np.float32)
    t_s = np.asarray(tgt_std, dtype=np.float32)
    aligned = (lab - src_mean) * (t_s / src_std) + t_m
    blended = (1.0 - strength) * lab + strength * aligned
    blended = np.clip(blended, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(blended, cv2.COLOR_LAB2RGB)


class GroundCoverCloudDataset(Dataset):
    """High-throughput pread shard dataset emitting raw uint8 RGB (H,W,3) and uint8 mask (H,W)."""

    def __init__(
        self,
        records: List[Dict],
        img_size: int = 512,
        is_train: bool = True,
        target_lab_samples: Optional[List] = None,
        rare_bank: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
        copypaste_prob: float = 0.30,
        lab_prob: float = 0.45,
        use_gpu_aug: Optional[bool] = None,
    ):
        self.records = records
        self.img_size = int(img_size)
        self.is_train = bool(is_train)
        self.target_lab_samples = target_lab_samples or []
        self.rare_bank = rare_bank or []
        self.copypaste_prob = float(copypaste_prob)
        self.lab_prob = float(lab_prob)
        # Default to zero-CPU raw emission unless legacy CPU-aug inputs are explicitly provided
        if use_gpu_aug is None:
            self.use_gpu_aug = not (bool(self.target_lab_samples) or bool(self.rare_bank))
        else:
            self.use_gpu_aug = bool(use_gpu_aug)
        self._shard_fds: Dict[str, int] = {}
        self._pid: int = os.getpid()

    def __len__(self) -> int:
        return len(self.records)

    def _ensure_pid_fds(self) -> Dict[str, int]:
        pid = os.getpid()
        if pid != self._pid:
            self._shard_fds = {}
            self._pid = pid
        return self._shard_fds

    def __del__(self) -> None:
        fds = getattr(self, "_shard_fds", None)
        if fds:
            for fd in fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            fds.clear()

    def _load_crop(self, rec: Dict) -> Tuple[np.ndarray, np.ndarray]:
        fd_cache = self._ensure_pid_fds()
        return load_tile_from_record(rec, fd_cache=fd_cache)

    def _augment(self, img: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Legacy CPU augmentation path (retained for backward compatibility)
        if self.rare_bank and random.random() < self.copypaste_prob:
            p_img, p_msk = self.rare_bank[random.randrange(len(self.rare_bank))]
            ph, pw = p_msk.shape
            ih, iw = mask.shape
            if ph < ih and pw < iw:
                py = random.randint(0, ih - ph)
                px = random.randint(0, iw - pw)
                fg = p_msk > 0
                img[py:py + ph, px:px + pw][fg] = p_img[fg]
                mask[py:py + ph, px:px + pw][fg] = p_msk[fg]

        k = random.randint(0, 3)
        if k:
            img = np.rot90(img, k)
            mask = np.rot90(mask, k)
        if random.random() < 0.5:
            img = np.fliplr(img)
            mask = np.fliplr(mask)
        if random.random() < 0.5:
            img = np.flipud(img)
            mask = np.flipud(mask)

        h, w = img.shape[:2]
        if random.random() < 0.65:
            scale = random.uniform(0.75, 1.25)
            nh, nw = int(h * scale), int(w * scale)
            img_s = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            msk_s = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
            if nh >= self.img_size and nw >= self.img_size:
                y0 = random.randint(0, nh - self.img_size)
                x0 = random.randint(0, nw - self.img_size)
                img = img_s[y0:y0 + self.img_size, x0:x0 + self.img_size]
                mask = msk_s[y0:y0 + self.img_size, x0:x0 + self.img_size]
            else:
                pad_h = max(0, self.img_size - nh)
                pad_w = max(0, self.img_size - nw)
                img = cv2.copyMakeBorder(img_s, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
                mask = cv2.copyMakeBorder(msk_s, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=255)
                img = img[:self.img_size, :self.img_size]
                mask = mask[:self.img_size, :self.img_size]
        elif h != self.img_size or w != self.img_size:
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        if self.target_lab_samples and random.random() < self.lab_prob:
            img = apply_reinhard_lab(img, self.target_lab_samples, strength=random.uniform(0.45, 0.85))

        if random.random() < 0.6:
            alpha = random.uniform(0.85, 1.15)
            beta = random.uniform(-16.0, 16.0)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        if random.random() < 0.25:
            ksize = random.choice((3, 5))
            img = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=random.uniform(0.3, 1.0))

        return np.ascontiguousarray(img), np.ascontiguousarray(mask)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        img, mask = self._load_crop(rec)
        if self.is_train and not self.use_gpu_aug:
            img, mask = self._augment(img, mask)
        elif not self.use_gpu_aug:
            if img.shape[0] != self.img_size or img.shape[1] != self.img_size:
                img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
                mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
            img = np.ascontiguousarray(img)
            mask = np.ascontiguousarray(mask)
        else:
            # Minimal-CPU raw emission for GPU augmentation + Triton norm pipeline
            cs = int(rec.get("crop_size", 512))
            if img.shape[0] != cs or img.shape[1] != cs:
                img = cv2.resize(img, (cs, cs), interpolation=cv2.INTER_LINEAR)
                mask = cv2.resize(mask, (cs, cs), interpolation=cv2.INTER_NEAREST)
            img = np.ascontiguousarray(img)
            mask = np.ascontiguousarray(mask)
        return torch.from_numpy(img), torch.from_numpy(mask)


def make_rare_class_sampler(records: List[Dict], building_boost: float = 2.0, water_boost: float = 2.2) -> WeightedRandomSampler:
    """Compute per-tile sampling weights favoring rare building and water scenes."""
    weights = []
    for r in records:
        w = 1.0
        if r.get("has_b"):
            w *= building_boost
        if r.get("has_w"):
            w *= water_boost
        weights.append(w)
    return WeightedRandomSampler(weights, num_samples=len(records), replacement=True)


def make_stage2_domain_weights(
    records: List[Dict],
    building_boost: float = 1.65,
    water_boost: float = 1.85,
    dom_floor: float = 0.25,
    dom_power: float = 1.5,
) -> List[float]:
    """Compute Stage-2 per-tile weights emphasizing full-canopy clean taxonomies, target domain similarity, and rare classes."""
    ds_mult = {"openearthmap": 2.2, "landcoverai": 1.8, "isprs": 2.0, "loveda": 0.65}
    weights: List[float] = []
    for r in records:
        sim = float(r.get("dom_sim", 0.5))
        w = ds_mult.get(r.get("dataset", ""), 1.0) * ((dom_floor + (1.0 - dom_floor) * sim) ** dom_power)
        if r.get("has_b"):
            w *= building_boost
        if r.get("has_w"):
            w *= water_boost
        weights.append(max(w, 1e-4))
    return weights


class DistributedWeightedSampler(Sampler[int]):
    """DDP-safe weighted sampler with deterministic per-epoch sampling and equal steps per rank."""

    def __init__(
        self,
        weights: Sequence[float],
        num_replicas: int = 1,
        rank: int = 0,
        num_samples_total: Optional[int] = None,
        seed: int = 42,
    ):
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.num_replicas = max(1, int(num_replicas))
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        total = int(num_samples_total) if num_samples_total is not None else len(self.weights)
        self.num_samples_per_rank = (total + self.num_replicas - 1) // self.num_replicas if total > 0 else 0
        self.total_size = self.num_samples_per_rank * self.num_replicas

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        if self.total_size == 0 or len(self.weights) == 0:
            return iter([])
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(self.weights, self.total_size, replacement=True, generator=g).tolist()
        return iter(indices[self.rank : self.total_size : self.num_replicas])

    def __len__(self) -> int:
        return self.num_samples_per_rank
