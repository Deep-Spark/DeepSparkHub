#!/usr/bin/env python3
# Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import argparse
import json
import os
import re
import sys
from decimal import Decimal, ROUND_HALF_UP

SKIP_ITERS = 2
DUAL_DIE_DEVICES = ("BI-V150S", "BI-V150")

# 每个 ixsmi 设备的 bf16 稠密峰值，单位 TFLOP/s。
# 粒度与 world_size 对齐：BI-V150 整卡双 die，ixsmi 里是两个设备，这里填单设备的值。
# 值为 None 表示还没确认，MFU 会留空而不是给一个错数。
PEAK_TFLOPS_BF16 = {
    "BI-V150S": 96.0,
    "BI-V150": None,
}

# 由 llm-train-bench config prepare 生成，配置化的 job 才有。
MODEL_FLOPS_FILE = "model_flops.json"


def read_text(paths):
    chunks = []
    for path in paths:
        with open(path, "r", errors="replace") as f:
            chunks.append(f.read())
    return "\n".join(chunks)


def list_logs(log_dir):
    if os.path.isfile(log_dir):
        parent = os.path.dirname(log_dir) or "."
        name = os.path.basename(log_dir)
        train_logs = [] if "smi" in name else [log_dir]
        smi_logs = [log_dir] if "smi" in name else []
        sibling_smi = os.path.join(parent, "smi.log")
        if os.path.isfile(sibling_smi):
            smi_logs.append(sibling_smi)
        return train_logs, smi_logs

    train_logs = []
    smi_logs = []
    for name in sorted(os.listdir(log_dir)):
        if not name.endswith(".log"):
            continue
        path = os.path.join(log_dir, name)
        if "smi" in name:
            smi_logs.append(path)
        else:
            train_logs.append(path)
    return train_logs, smi_logs


def chip_factor(text):
    for name in DUAL_DIE_DEVICES:
        if name in text:
            return 2
    return 1


def max_memory_mib(text):
    # Table form from `ixsmi -l`: "30020MiB / 32768MiB"
    values = [int(v) for v in re.findall(r"(\d+)\s*MiB\s*/\s*\d+\s*MiB", text)]
    if values:
        return max(values)
    # CSV form from `--query-gpu=memory.used,memory.total --format=csv`: "66 MiB, 32768 MiB"
    values = [int(v) for v in re.findall(r"(\d+)\s*MiB,\s*\d+\s*MiB", text)]
    if values:
        return max(values)
    # CSV nounits: "66, 32768"
    values = [int(a) for a, _ in re.findall(r"(?m)^(?:[^,\n]+,\s*)?(\d+),\s*(\d+)\s*$", text)]
    if values:
        return max(values)
    return None


def device_name(text):
    for name in PEAK_TFLOPS_BF16:
        if name in text:
            return name
    return None


def load_theoretical_flops(out_dir):
    """读取配置算出的单次迭代 FLOPs；文件不存在说明该 case 还没配置化。"""
    path = os.path.join(out_dir, MODEL_FLOPS_FILE)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f).get("flops")
    except (ValueError, OSError) as exc:
        print(f"{MODEL_FLOPS_FILE} 解析失败，跳过 MFU: {exc}", file=sys.stderr)
        return None


def add_mfu(metrics, flops, text):
    """用理论 FLOPs 和硬件峰值补上 MFU；缺任何一项就留空。"""
    if not flops:
        return
    iter_time_ms = metrics.get("Iter_time(ms)")
    world_size = metrics.get("world_size")
    if not iter_time_ms or not world_size:
        return

    # 配置和实际跑的形状必须一致，否则是上一次运行留下的陈旧文件。
    for key, parsed in (("seq_length", metrics.get("SEQ")), ("batch_size", metrics.get("GBS"))):
        expected = flops.get(key)
        if expected is not None and parsed is not None and expected != parsed:
            print(
                f"{MODEL_FLOPS_FILE} 的 {key}={expected} 与日志里的 {parsed} 不一致，跳过 MFU",
                file=sys.stderr,
            )
            return

    total_flops = flops.get("total_flops")
    if not total_flops:
        return
    achieved = total_flops / (iter_time_ms / 1000) / world_size / 1e12
    metrics["theoretical_tflops_per_gpu"] = float(
        Decimal(f"{achieved:.4f}").quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    )

    device = device_name(text)
    peak = PEAK_TFLOPS_BF16.get(device) if device else None
    if not peak:
        print(f"设备 {device or '未知'} 的峰值算力未配置，mfu 留空", file=sys.stderr)
        return
    metrics["mfu"] = float(
        Decimal(f"{achieved / peak:.4f}").quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    )


def anchored_int(text, key):
    match = re.search(rf"(?m)^\s*{re.escape(key)}\s+\.+\s+(\d+)\s*$", text)
    if not match:
        return None
    return int(match.group(1))


def model_name(log_dir):
    path = os.path.dirname(log_dir) if os.path.isfile(log_dir) else log_dir
    base = os.path.basename(path.rstrip(os.sep))
    match = re.match(r"train_log_\d+_(.+)", base)
    if match:
        return match.group(1)
    return base


def parallel_config(text):
    match = re.search(
        r"world size:\s*(\d+).*?"
        r"data-parallel size:\s*(\d+).*?"
        r"context-parallel size:\s*(\d+).*?"
        r"tensor-model-parallel size:\s*(\d+).*?"
        r"pipeline-model-parallel size:\s*(\d+)",
        text,
    )
    if not match:
        return {}
    keys = ("world_size", "DP", "CP", "TP", "PP")
    return {key: int(value) for key, value in zip(keys, match.groups())}


def parse_megatron(text):
    parallel = parallel_config(text)
    world_size = parallel.get("world_size")
    global_batch_size = anchored_int(text, "global_batch_size")
    seq_length = anchored_int(text, "seq_length")

    by_iter = {}
    pattern = re.compile(
        r"iteration\s+(\d+)/\s*(\d+)\s+\|"
        r".*?elapsed time per iteration \(ms\):\s*([0-9.]+)"
        r".*?lm loss:\s*([0-9.E+-]+)"
    )
    for match in pattern.finditer(text):
        step = int(match.group(1))
        total = int(match.group(2))
        elapsed_ms = float(match.group(3))
        loss = float(match.group(4))
        by_iter[step] = (total, elapsed_ms, loss)

    if not by_iter:
        return None

    steps = sorted(by_iter)
    steady = [step for step in steps if step > SKIP_ITERS] or steps
    mean_ms = sum(by_iter[step][1] for step in steady) / len(steady)
    iter_time = Decimal(f"{mean_ms:.2f}")
    iter_time_ms = float(iter_time)
    last_step = steps[-1]
    total_steps, _, last_loss = by_iter[last_step]

    iter_per_s = float((Decimal(1000) / iter_time).quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP))
    factor = chip_factor(text)
    tg = None
    if global_batch_size and seq_length and world_size:
        tg = float(
            (Decimal(global_batch_size) * seq_length * 1000 / iter_time / world_size * factor)
            .quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        )

    loss_curve = [
        {
            "iter": step,
            "elapsed_ms": by_iter[step][1],
            "lm_loss": by_iter[step][2],
        }
        for step in steps
    ]

    return {
        "Model": None,
        "GBS": global_batch_size,
        "SEQ": seq_length,
        "world_size": world_size,
        "DP": parallel.get("DP"),
        "TP": parallel.get("TP"),
        "CP": parallel.get("CP"),
        "PP": parallel.get("PP"),
        "Iter_time(ms)": iter_time_ms,
        "iter/s": iter_per_s,
        "tg": tg,
        "last_loss": last_loss,
        "max_memory_mib": None,
        "steps": total_steps,
        "loss_curve": loss_curve,
    }


def to_result(metrics):
    """Stable JSON schema for result.json."""
    return {
        "model": metrics.get("Model"),
        "gbs": metrics.get("GBS"),
        "seq": metrics.get("SEQ"),
        "world_size": metrics.get("world_size"),
        "dp": metrics.get("DP"),
        "tp": metrics.get("TP"),
        "cp": metrics.get("CP"),
        "pp": metrics.get("PP"),
        "iter_time_ms": metrics.get("Iter_time(ms)"),
        "iter_per_s": metrics.get("iter/s"),
        "tg": metrics.get("tg"),
        "theoretical_tflops_per_gpu": metrics.get("theoretical_tflops_per_gpu"),
        "mfu": metrics.get("mfu"),
        "last_loss": metrics.get("last_loss"),
        "max_memory_mib": metrics.get("max_memory_mib"),
        "steps": metrics.get("steps"),
    }


def main():
    parser = argparse.ArgumentParser(description="Extract Megatron pretrain benchmark metrics")
    parser.add_argument("log_dir", help="training log directory, or a single log file")
    args = parser.parse_args()

    if not os.path.exists(args.log_dir):
        print(f"path not found: {args.log_dir}", file=sys.stderr)
        return 1

    train_logs, smi_logs = list_logs(args.log_dir)
    if not train_logs:
        print(f"no training log under {args.log_dir}", file=sys.stderr)
        return 1

    out_dir = args.log_dir if os.path.isdir(args.log_dir) else (os.path.dirname(args.log_dir) or ".")
    env_path = os.path.join(out_dir, "env.json")
    env_text = read_text([env_path]) if os.path.isfile(env_path) else ""

    train_text = read_text(train_logs)
    smi_text = read_text(smi_logs) if smi_logs else ""
    # env.json carries GPU names; CSV smi.log often does not (needed for BI-V150 dual-die tg)
    metrics = parse_megatron(train_text + "\n" + smi_text + "\n" + env_text)
    if not metrics or metrics.get("iter/s") is None or metrics.get("last_loss") is None:
        print(f"failed to parse pretrain metrics from {train_logs}", file=sys.stderr)
        return 1

    metrics["Model"] = model_name(args.log_dir)
    metrics["max_memory_mib"] = max_memory_mib(smi_text)
    if metrics["max_memory_mib"] is None:
        print("smi log missing, max_memory_mib is null", file=sys.stderr)

    add_mfu(metrics, load_theoretical_flops(out_dir), smi_text + "\n" + env_text)

    result = to_result(metrics)
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    print(text, end="")

    out_path = os.path.join(out_dir, "result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)

    loss_payload = {
        "model": result.get("model"),
        "steps": result.get("steps"),
        "last_loss": result.get("last_loss"),
        "curve": metrics.get("loss_curve") or [],
    }
    loss_path = os.path.join(out_dir, "loss.json")
    with open(loss_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(loss_payload, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
