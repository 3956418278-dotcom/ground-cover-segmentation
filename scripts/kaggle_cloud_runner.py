"""Ephemeral Kaggle Cloud Kernel packager, pusher, status checker, output puller, and submitter."""

import argparse
import base64
import json
import os
import shutil
import subprocess
import tempfile
import time
from typing import List


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMP_SLUG = "ground-cover-segmentation-challenge-by-duality-ai-lunate-ai"


def _get_kaggle_username() -> str:
    for p in ("~/.kaggle/credentials.json", "~/.kaggle/kaggle.json"):
        ep = os.path.expanduser(p)
        if os.path.exists(ep):
            with open(ep, "r", encoding="utf-8") as f:
                data = json.load(f)
            u = data.get("username", "").strip()
            if u:
                return u
    raise RuntimeError("Could not find Kaggle username in ~/.kaggle/credentials.json or ~/.kaggle/kaggle.json")


def _run_kaggle(args: List[str]) -> str:
    env = os.environ.copy()
    env["PATH"] = os.path.expanduser("~/.local/bin") + ":" + env.get("PATH", "")
    cmd = ["uvx", "--with", "six", "kaggle"] + args
    proc = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command {' '.join(cmd)} failed ({proc.returncode}):\n{proc.stdout}")
    return proc.stdout


def build_self_contained_script(entry_script_rel: str, script_args: List[str], use_torchrun: bool) -> str:
    """Embed src/ and entry script into a single self-contained Kaggle runner script."""
    files_b64 = {}
    src_root = os.path.join(REPO_ROOT, "src")
    for root, _, files in os.walk(src_root):
        for fn in sorted(files):
            if fn.endswith(".py"):
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, REPO_ROOT).replace("\\", "/")
                with open(full, "rb") as f:
                    files_b64[rel] = base64.b64encode(f.read()).decode("ascii")

    # Add __init__.py markers so package imports work cleanly
    for pkg in ("src/__init__.py", "src/ops/__init__.py", "src/data/__init__.py", "src/models/__init__.py", "src/engine/__init__.py"):
        files_b64.setdefault(pkg, "")

    entry_full = os.path.join(REPO_ROOT, entry_script_rel)
    with open(entry_full, "rb") as f:
        files_b64[entry_script_rel] = base64.b64encode(f.read()).decode("ascii")

    bundle_json = json.dumps(files_b64)
    args_json = json.dumps(script_args)

    return f'''"""Auto-generated self-contained Kaggle Cloud runner."""
import base64
import json
import os
import subprocess
import sys

PKG_ROOT = "/tmp/gc_pkg"
os.makedirs(PKG_ROOT, exist_ok=True)
BUNDLE = json.loads({bundle_json!r})
for rel, b64 in BUNDLE.items():
    out_p = os.path.join(PKG_ROOT, rel)
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    with open(out_p, "wb") as fh:
        fh.write(base64.b64decode(b64))

# Ensure required libraries are available
for mod, pip_name in [("timm", "timm"), ("triton", "triton")]:
    try:
        __import__(mod)
    except Exception:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name], check=True)

env = os.environ.copy()
env["PYTHONPATH"] = PKG_ROOT + ":" + env.get("PYTHONPATH", "")
env["OMP_NUM_THREADS"] = "2"
env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

entry = os.path.join(PKG_ROOT, {entry_script_rel!r})
extra_args = json.loads({args_json!r})

if {use_torchrun!r}:
    import torch
    ngpu = max(1, torch.cuda.device_count())
    cmd = ["torchrun", f"--nproc_per_node={{ngpu}}", "--master_port=29517", entry] + extra_args
else:
    cmd = [sys.executable, entry] + extra_args

print("LAUNCHING:", " ".join(cmd), flush=True)
proc = subprocess.run(cmd, env=env)
if proc.returncode != 0:
    sys.exit(proc.returncode)
'''


def push_kernel(
    kernel_slug: str,
    title: str,
    entry_script_rel: str,
    script_args: List[str],
    dataset_sources: List[str],
    kernel_sources: List[str],
    competition_sources: List[str],
    use_torchrun: bool,
    gpu: bool = True,
) -> None:
    user = _get_kaggle_username()
    stage_dir = tempfile.mkdtemp(prefix=f"kaggle_stage_{kernel_slug}_")
    try:
        code_body = build_self_contained_script(entry_script_rel, script_args, use_torchrun=use_torchrun)
        code_path = os.path.join(stage_dir, "run_kernel.py")
        with open(code_path, "w", encoding="utf-8") as f:
            f.write(code_body)

        # Ensure title slugifies identically to kernel_slug on Kaggle's first push
        clean_title = kernel_slug.replace("-", " ")
        meta = {
            "id": f"{user}/{kernel_slug}",
            "title": clean_title,
            "code_file": "run_kernel.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": gpu,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": dataset_sources,
            "competition_sources": competition_sources,
            "kernel_sources": [f"{user}/{ks}" if "/" not in ks else ks for ks in kernel_sources],
            "machine_shape": "NvidiaTeslaT4" if gpu else None,
        }
        if meta["machine_shape"] is None:
            del meta["machine_shape"]
        meta_path = os.path.join(stage_dir, "kernel-metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        out = _run_kaggle(["kernels", "push", "-p", stage_dir])
        print(out.strip())
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def status_kernel(kernel_slug: str) -> str:
    user = _get_kaggle_username()
    out = _run_kaggle(["kernels", "status", f"{user}/{kernel_slug}"])
    print(out.strip())
    return out.strip()


def pull_kernel_output(kernel_slug: str, dest_dir: str) -> None:
    user = _get_kaggle_username()
    os.makedirs(dest_dir, exist_ok=True)
    out = _run_kaggle(["kernels", "output", f"{user}/{kernel_slug}", "-p", dest_dir])
    print(out.strip())


def submit_csv(csv_path: str, message: str) -> None:
    out = _run_kaggle(["competitions", "submit", "-c", COMP_SLUG, "-f", csv_path, "-m", message])
    print(out.strip())


def list_submissions() -> None:
    out = _run_kaggle(["competitions", "submissions", "-c", COMP_SLUG])
    print(out.strip())


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p_push = sub.add_parser("push")
    p_push.add_argument("--slug", required=True)
    p_push.add_argument("--title", required=True)
    p_push.add_argument("--entry", required=True)
    p_push.add_argument("--datasets", nargs="*", default=[])
    p_push.add_argument("--kernels", nargs="*", default=[])
    p_push.add_argument("--torchrun", action="store_true")
    p_push.add_argument("--no-comp", action="store_true")
    p_push.add_argument("--cpu", action="store_true")
    p_push.add_argument("--args", nargs=argparse.REMAINDER, default=[])

    p_st = sub.add_parser("status")
    p_st.add_argument("--slug", required=True)

    p_out = sub.add_parser("output")
    p_out.add_argument("--slug", required=True)
    p_out.add_argument("--dest", required=True)

    p_sub = sub.add_parser("submit")
    p_sub.add_argument("--file", required=True)
    p_sub.add_argument("--message", required=True)

    sub.add_parser("submissions")

    ns = p.parse_args()
    if ns.cmd == "push":
        clean_args = list(ns.args)
        if clean_args and clean_args[0] == "--":
            clean_args = clean_args[1:]
        push_kernel(
            kernel_slug=ns.slug,
            title=ns.title,
            entry_script_rel=ns.entry,
            script_args=clean_args,
            dataset_sources=ns.datasets,
            kernel_sources=ns.kernels,
            competition_sources=[] if ns.no_comp else [COMP_SLUG],
            use_torchrun=ns.torchrun,
            gpu=(not ns.cpu),
        )
    elif ns.cmd == "status":
        status_kernel(ns.slug)
    elif ns.cmd == "output":
        pull_kernel_output(ns.slug, ns.dest)
    elif ns.cmd == "submit":
        submit_csv(ns.file, ns.message)
    elif ns.cmd == "submissions":
        list_submissions()


if __name__ == "__main__":
    main()
