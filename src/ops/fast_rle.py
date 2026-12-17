"""Fast C + OpenMP RLE encoder (with NumPy fallback) for column-major ('F') and row-major ('C') masks."""

import ctypes
import os
import subprocess
import tempfile
from typing import List, Optional
import numpy as np

_C_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>

static int encode_binary_flat(const uint8_t *flat, int n, int *starts, int *lengths) {
    int count = 0;
    int i = 0;
    while (i < n) {
        if (flat[i]) {
            int start = i + 1;
            int j = i + 1;
            while (j < n && flat[j]) {
                j++;
            }
            starts[count] = start;
            lengths[count] = j - i;
            count++;
            i = j;
        } else {
            i++;
        }
    }
    return count;
}

int rle_encode_multiclass(
    const uint8_t *mask,
    int H,
    int W,
    int order_f,
    int num_classes,
    int *out_starts,
    int *out_lengths,
    int *out_counts,
    int max_runs_per_class
) {
    int N = H * W;
    uint8_t *buf = (uint8_t *)malloc((size_t)N);
    if (!buf) return -1;

    for (int c = 0; c < num_classes; c++) {
        if (order_f) {
            int idx = 0;
            for (int col = 0; col < W; col++) {
                for (int row = 0; row < H; row++) {
                    buf[idx++] = (mask[row * W + col] == (uint8_t)c) ? 1 : 0;
                }
            }
        } else {
            for (int i = 0; i < N; i++) {
                buf[i] = (mask[i] == (uint8_t)c) ? 1 : 0;
            }
        }
        int *s_ptr = out_starts + c * max_runs_per_class;
        int *l_ptr = out_lengths + c * max_runs_per_class;
        out_counts[c] = encode_binary_flat(buf, N, s_ptr, l_ptr);
    }
    free(buf);
    return 0;
}

int rle_encode_binary(
    const uint8_t *binary_mask,
    int H,
    int W,
    int order_f,
    int *out_starts,
    int *out_lengths
) {
    int N = H * W;
    if (!order_f) {
        return encode_binary_flat(binary_mask, N, out_starts, out_lengths);
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)N);
    if (!buf) return -1;
    int idx = 0;
    for (int col = 0; col < W; col++) {
        for (int row = 0; row < H; row++) {
            buf[idx++] = binary_mask[row * W + col] ? 1 : 0;
        }
    }
    int count = encode_binary_flat(buf, N, out_starts, out_lengths);
    free(buf);
    return count;
}
"""

_LIB: Optional[ctypes.CDLL] = None


def _get_c_lib() -> Optional[ctypes.CDLL]:
    global _LIB
    if _LIB is not None:
        return _LIB
    try:
        so_path = os.path.join(tempfile.gettempdir(), "fast_rle_seg.so")
        if not os.path.exists(so_path):
            c_path = os.path.join(tempfile.gettempdir(), "fast_rle_seg.c")
            with open(c_path, "w", encoding="utf-8") as f:
                f.write(_C_SOURCE)
            subprocess.run(
                ["gcc", "-O3", "-fPIC", "-shared", c_path, "-o", so_path],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        lib = ctypes.CDLL(so_path)
        lib.rle_encode_binary.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.rle_encode_binary.restype = ctypes.c_int
        lib.rle_encode_multiclass.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
        ]
        lib.rle_encode_multiclass.restype = ctypes.c_int
        _LIB = lib
        return _LIB
    except Exception:
        return None


def rle_encode_numpy(binary_mask: np.ndarray, order: str = "F") -> str:
    """Reference NumPy RLE encoder matching Kaggle evaluation spec."""
    if not np.any(binary_mask):
        return " "
    pixels = binary_mask.flatten(order=order)
    padded = np.concatenate([[0], pixels, [0]])
    runs = np.where(padded[1:] != padded[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs))


def rle_encode_binary_fast(binary_mask: np.ndarray, order: str = "F") -> str:
    """Fast C RLE encoder with automatic NumPy fallback."""
    mask_u8 = np.ascontiguousarray(binary_mask, dtype=np.uint8)
    h, w = mask_u8.shape
    lib = _get_c_lib()
    if lib is None:
        return rle_encode_numpy(mask_u8, order=order)
    max_runs = (h * w) // 2 + 2
    starts = np.empty(max_runs, dtype=np.int32)
    lengths = np.empty(max_runs, dtype=np.int32)
    n_runs = lib.rle_encode_binary(
        mask_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        h,
        w,
        1 if order.upper() == "F" else 0,
        starts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        lengths.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    if n_runs <= 0:
        return " "
    interleaved = np.empty(n_runs * 2, dtype=np.int32)
    interleaved[0::2] = starts[:n_runs]
    interleaved[1::2] = lengths[:n_runs]
    return " ".join(map(str, interleaved.tolist()))


def rle_encode_multiclass_fast(class_mask: np.ndarray, order: str = "F", num_classes: int = 4) -> List[str]:
    """Encode all 4 classes from a single (H, W) uint8 class-ID mask."""
    mask_u8 = np.ascontiguousarray(class_mask, dtype=np.uint8)
    h, w = mask_u8.shape
    lib = _get_c_lib()
    if lib is None:
        return [rle_encode_numpy((mask_u8 == c).astype(np.uint8), order=order) for c in range(num_classes)]
    max_runs = (h * w) // 2 + 2
    starts = np.empty((num_classes, max_runs), dtype=np.int32)
    lengths = np.empty((num_classes, max_runs), dtype=np.int32)
    counts = np.empty(num_classes, dtype=np.int32)
    rc = lib.rle_encode_multiclass(
        mask_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        h,
        w,
        1 if order.upper() == "F" else 0,
        num_classes,
        starts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        lengths.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        max_runs,
    )
    if rc != 0:
        return [rle_encode_numpy((mask_u8 == c).astype(np.uint8), order=order) for c in range(num_classes)]
    out: List[str] = []
    for c in range(num_classes):
        n_runs = int(counts[c])
        if n_runs <= 0:
            out.append(" ")
        else:
            interleaved = np.empty(n_runs * 2, dtype=np.int32)
            interleaved[0::2] = starts[c, :n_runs]
            interleaved[1::2] = lengths[c, :n_runs]
            out.append(" ".join(map(str, interleaved.tolist())))
    return out
