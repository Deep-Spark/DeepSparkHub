#!/usr/bin/env python3
# Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Dump runtime environment (packages, SDK, hardware) into LOG_DIR/env.json."""
import argparse
import json
import os
import re
import subprocess
import sys

PACKAGES = (
    "megatron-lm",
    "ixte",
    "ixmegatron",
    "flash_attn",
    "torch",
    "transformer_engine",
)


def pip_version(name):
    try:
        out = subprocess.check_output(
            [sys.executable, "-m", "pip", "show", name],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    for line in out.splitlines():
        if line.startswith("Version:"):
            return line.split(":", 1)[1].strip()
    return None


def import_version(module_name):
    try:
        mod = __import__(module_name)
    except Exception:
        return None
    return getattr(mod, "__version__", None)


def run_text(cmd):
    try:
        return subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return ""


def parse_ixsmi(text):
    sdk = {}
    match = re.search(
        r"IX-ML:\s*(\S+)\s+Driver Version:\s*(\S+)\s+CUDA Version:\s*(\S+)",
        text,
    )
    if match:
        sdk = {
            "ix_ml": match.group(1),
            "driver": match.group(2),
            "cuda": match.group(3),
        }

    gpus = []
    for name in re.findall(r"^\|\s*\d+\s+([A-Za-z0-9 ._-]+?)\s+\|", text, re.M):
        name = name.strip()
        if name and name != "Name":
            gpus.append(name)

    mem = re.findall(r"(\d+)MiB\s*/\s*(\d+)MiB", text)
    hardware = {
        "gpu_count": len(gpus) if gpus else None,
        "gpu_name": gpus[0] if gpus else None,
        "gpu_names": sorted(set(gpus)) if gpus else [],
        "memory_total_mib": int(mem[0][1]) if mem else None,
    }
    return sdk, hardware


def corex_root():
    for path in ("/usr/local/corex", "/usr/local/corex-5.0.0"):
        if os.path.isdir(path):
            return path
    which = run_text(["bash", "-lc", "command -v ixsmi"]).strip()
    if which:
        # /usr/local/corex/bin/ixsmi -> /usr/local/corex
        return os.path.dirname(os.path.dirname(which))
    return None


def collect():
    packages = {name: pip_version(name) for name in PACKAGES}
    # ixte may expose TE without a separate pip distribution
    if not packages.get("transformer_engine"):
        packages["transformer_engine"] = import_version("transformer_engine")
    if not packages.get("torch"):
        packages["torch"] = import_version("torch")

    ixsmi_text = run_text(["ixsmi"])
    sdk, hardware = parse_ixsmi(ixsmi_text)
    root = corex_root()
    if root:
        sdk.setdefault("corex_root", root)
        base = os.path.basename(os.path.realpath(root))
        if base.startswith("corex"):
            sdk.setdefault("corex", base)

    return {
        "packages": packages,
        "sdk": sdk,
        "hardware": hardware,
    }


def main():
    parser = argparse.ArgumentParser(description="Dump pretrain runtime environment")
    parser.add_argument("log_dir", help="training log directory")
    args = parser.parse_args()

    if not os.path.isdir(args.log_dir):
        print(f"log dir not found: {args.log_dir}", file=sys.stderr)
        return 1

    payload = collect()
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    out_path = os.path.join(args.log_dir, "env.json")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
