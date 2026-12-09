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
FRAMEWORK_LLAMA_FACTORY = "llama-factory"
FRAMEWORK_MEGATRON_BRIDGE = "megatron-bridge"


def read_text(paths):
    chunks = []
    for path in paths:
        with open(path, "r", errors="replace") as f:
            chunks.append(f.read())
    return "\n".join(chunks)


def list_logs(log_dir):
    train_logs = []
    smi_logs = []
    for name in sorted(os.listdir(log_dir)):
        if not name.endswith(".log"):
            continue
        path = os.path.join(log_dir, name)
        if "smi" in name:
            smi_logs.append(path)
        elif "_import_" in name:
            continue
        else:
            train_logs.append(path)
    return train_logs, smi_logs


def load_run_json(log_dir):
    path = os.path.join(log_dir, "run.json")
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def anchored_int(text, key):
    match = re.search(rf"(?m)^\s*{re.escape(key)}\s+\.+\s+(\d+)\s*$", text)
    if not match:
        return None
    return int(match.group(1))


def parallel_config(text):
    match = re.search(
        r"world size:\s*(\d+).*?"
        r"data-parallel size:\s*(\d+).*?"
        r"context-parallel size:\s*(\d+).*?"
        r"tensor-model-parallel size:\s*(\d+).*?"
        r"pipeline-model-parallel size:\s*(\d+)",
        text,
        re.S,
    )
    if not match:
        return {}
    world_size, dp, cp, tp, pp = (int(v) for v in match.groups())
    return {"world_size": world_size, "DP": dp, "CP": cp, "TP": tp, "PP": pp}


def chip_factor(text):
    for name in DUAL_DIE_DEVICES:
        if name in text:
            return 2
    return 1


def max_memory_mib(text):
    # CSV form from `--query-gpu=memory.used,memory.total --format=csv`: "66 MiB, 32768 MiB"
    values = [int(v) for v in re.findall(r"(\d+)\s*MiB,\s*\d+\s*MiB", text)]
    if values:
        return max(values)
    # Table form from `ixsmi -l`: "30020MiB / 32768MiB"
    values = [int(v) for v in re.findall(r"(\d+)\s*MiB\s*/\s*\d+\s*MiB", text)]
    if values:
        return max(values)
    return None


def first_int(pattern, text):
    match = re.search(pattern, text)
    if not match:
        return None
    return int(match.group(1).replace(",", ""))


def args_value(args_text, key):
    """Last `key: value` of the effective train args (overrides are appended at the end)."""
    matches = re.findall(rf"(?m)^{re.escape(key)}:\s*(\S+)\s*$", args_text)
    return matches[-1] if matches else None


def model_name(log_dir):
    base = os.path.basename(os.path.abspath(log_dir).rstrip(os.sep))
    match = re.match(r"train_log_\d+_(.+)", base)
    if match:
        return match.group(1)
    return base


def clock_seconds(text):
    """Seconds of a tqdm clock such as `01:02` or `1:02:03`."""
    seconds = 0
    for part in text.split(":"):
        seconds = seconds * 60 + int(part)
    return seconds


def progress_clock(text, planned_steps):
    """Cumulative elapsed seconds by step from the tqdm bar of the training loop (first sighting per step).

    Example: `2/30 [00:15<03:34,  7.66s/it]` -> {2: 15}
    """
    pattern = re.compile(r"(\d+)/(\d+)\s+\[([\d:]+)<[^\]]*?(?:s/it|it/s)\]")
    clock = {}
    for step, total, elapsed in pattern.findall(text):
        if planned_steps and int(total) != planned_steps:
            continue
        step = int(step)
        if step == 0:
            continue
        clock.setdefault(step, clock_seconds(elapsed))
    return clock


def step_times_ms(clock):
    """Per-step wall time (ms) from cumulative seconds; gaps are spread evenly."""
    times = {}
    prev_step, prev_sec = 0, 0
    for step in sorted(clock):
        gap = step - prev_step
        per_step = (clock[step] - prev_sec) * 1000.0 / gap
        for i in range(prev_step + 1, step + 1):
            times[i] = per_step
        prev_step, prev_sec = step, clock[step]
    return times


def loss_curve(state_text, train_text):
    """[(step, loss)] from trainer_state.json, falling back to the training log."""
    if state_text:
        try:
            history = json.loads(state_text).get("log_history", [])
        except json.JSONDecodeError:
            history = []
        curve = [(e["step"], float(e["loss"])) for e in history if "loss" in e and "step" in e]
        if curve:
            return curve
    values = re.findall(r"\{'loss':\s*'?([0-9.eE+-]+)'?", train_text)
    return [(i + 1, float(v)) for i, v in enumerate(values)]


def parse_llamafactory(train_text, args_text, state_text, env_text):
    global_batch_size = first_int(
        r"Total train batch size \(w\. parallel, distributed & accumulation\) = ([\d,]+)", train_text
    )
    micro_batch = first_int(r"Instantaneous batch size per device = ([\d,]+)", train_text)
    grad_accum = first_int(r"Gradient Accumulation steps = ([\d,]+)", train_text)
    planned_steps = first_int(r"Total optimization steps = ([\d,]+)", train_text)
    zero_stage = first_int(r"zero_optimization_stage\s+\.+\s+(\d+)", train_text)

    world_size = first_int(r"(?m)^.*?\bworld_size\s+\.+\s+(\d+)\s*$", train_text)
    if not world_size and global_batch_size and micro_batch and grad_accum:
        world_size = global_batch_size // (micro_batch * grad_accum)

    seq = args_value(args_text, "cutoff_len")
    seq_length = int(seq) if seq else None

    curve = loss_curve(state_text, train_text)
    if not curve:
        return None

    clock = progress_clock(train_text, planned_steps)
    times = step_times_ms(clock)
    summary = re.search(r"'train_runtime':\s*'?([0-9.]+)'?", train_text)
    train_runtime = float(summary.group(1)) if summary else None

    last_clock_step = max(clock) if clock else 0
    iter_time_ms = None
    if last_clock_step:
        base_steps = [s for s in clock if s <= SKIP_ITERS]
        base = max(base_steps) if base_steps else 0
        if last_clock_step > base:
            span = clock[last_clock_step] - (clock[base] if base else 0)
            iter_time_ms = span * 1000.0 / (last_clock_step - base)
    if iter_time_ms is None and train_runtime and planned_steps:
        iter_time_ms = train_runtime * 1000.0 / planned_steps
    if not iter_time_ms:
        return None

    iter_time = Decimal(f"{iter_time_ms:.2f}")
    iter_time_ms = float(iter_time)
    iter_per_s = float((Decimal(1000) / iter_time).quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP))
    factor = chip_factor(train_text + "\n" + env_text)

    tg = None
    samples_per_s = None
    if global_batch_size and seq_length and world_size:
        tg = float(
            (Decimal(global_batch_size) * seq_length * 1000 / iter_time / world_size * factor)
            .quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        )
    if global_batch_size:
        samples_per_s = float(
            (Decimal(global_batch_size) * 1000 / iter_time).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
        )

    last_step, last_loss = curve[-1]
    backend = "mbridge" if re.search(r"(?m)^mbridge:", args_text) else "transformers"

    return {
        "Model": None,
        "GBS": global_batch_size,
        "SEQ": seq_length,
        "world_size": world_size,
        "DP": world_size,
        "TP": 1,
        "CP": 1,
        "PP": 1,
        "Iter_time(ms)": iter_time_ms,
        "iter/s": iter_per_s,
        "tg": tg,
        "last_loss": last_loss,
        "max_memory_mib": None,
        "steps": planned_steps or last_step,
        "framework": FRAMEWORK_LLAMA_FACTORY,
        "backend": backend,
        "finetuning_type": args_value(args_text, "finetuning_type"),
        "zero": zero_stage,
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "samples_per_s": samples_per_s,
        "loss_curve": [
            {"iter": step, "elapsed_ms": times.get(step), "lm_loss": loss}
            for step, loss in curve
        ],
    }


def parse_megatron_bridge(train_text, env_text, run_cfg):
    """Parse Megatron-Bridge recipe logs (iteration N/M | elapsed | lm loss)."""
    parallel = parallel_config(train_text)
    world_size = parallel.get("world_size") or run_cfg.get("world_size")
    global_batch_size = anchored_int(train_text, "global_batch_size") or run_cfg.get("global_batch_size")
    seq_length = anchored_int(train_text, "seq_length") or run_cfg.get("seq_length")
    micro_batch = anchored_int(train_text, "micro_batch_size") or run_cfg.get("micro_batch_size")

    by_iter = {}
    pattern = re.compile(
        r"iteration\s+(\d+)/\s*(\d+)\s+\|"
        r".*?elapsed time per iteration \(ms\):\s*([0-9.]+)"
        r".*?lm loss:\s*([0-9.E+-]+)"
    )
    for match in pattern.finditer(train_text):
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
    factor = chip_factor(train_text + "\n" + env_text)
    tg = None
    samples_per_s = None
    if global_batch_size and seq_length and world_size:
        tg = float(
            (Decimal(global_batch_size) * seq_length * 1000 / iter_time / world_size * factor)
            .quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        )
    if global_batch_size:
        samples_per_s = float(
            (Decimal(global_batch_size) * 1000 / iter_time).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
        )

    dp = parallel.get("DP")
    if dp is None and world_size and parallel.get("TP") and parallel.get("PP") and parallel.get("CP"):
        model_parallel = parallel["TP"] * parallel["PP"] * parallel["CP"]
        if model_parallel and world_size % model_parallel == 0:
            dp = world_size // model_parallel
    if dp is None and world_size and run_cfg.get("tp") and run_cfg.get("pp") and run_cfg.get("cp"):
        model_parallel = int(run_cfg["tp"]) * int(run_cfg["pp"]) * int(run_cfg["cp"])
        if model_parallel and world_size % model_parallel == 0:
            dp = world_size // model_parallel

    return {
        "Model": None,
        "GBS": global_batch_size,
        "SEQ": seq_length,
        "world_size": world_size,
        "DP": dp,
        "TP": parallel.get("TP") or run_cfg.get("tp"),
        "CP": parallel.get("CP") or run_cfg.get("cp"),
        "PP": parallel.get("PP") or run_cfg.get("pp"),
        "Iter_time(ms)": iter_time_ms,
        "iter/s": iter_per_s,
        "tg": tg,
        "last_loss": last_loss,
        "max_memory_mib": None,
        "steps": total_steps,
        "framework": FRAMEWORK_MEGATRON_BRIDGE,
        "backend": None,
        "finetuning_type": run_cfg.get("finetuning_type"),
        "zero": None,
        "micro_batch": micro_batch,
        "grad_accum": None,
        "samples_per_s": samples_per_s,
        "loss_curve": [
            {"iter": step, "elapsed_ms": by_iter[step][1], "lm_loss": by_iter[step][2]}
            for step in steps
        ],
    }


def to_result(metrics):
    """Stable JSON schema for result.json (first 14 keys match the pretrain schema)."""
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
        "last_loss": metrics.get("last_loss"),
        "max_memory_mib": metrics.get("max_memory_mib"),
        "steps": metrics.get("steps"),
        "framework": metrics.get("framework"),
        "backend": metrics.get("backend"),
        "finetuning_type": metrics.get("finetuning_type"),
        "zero": metrics.get("zero"),
        "micro_batch": metrics.get("micro_batch"),
        "grad_accum": metrics.get("grad_accum"),
        "samples_per_s": metrics.get("samples_per_s"),
    }


def read_optional(path):
    return read_text([path]) if os.path.isfile(path) else ""


def main():
    parser = argparse.ArgumentParser(description="Extract SFT benchmark metrics")
    parser.add_argument("log_dir", help="training log directory")
    args = parser.parse_args()

    if not os.path.isdir(args.log_dir):
        print(f"log dir not found: {args.log_dir}", file=sys.stderr)
        return 1

    train_logs, smi_logs = list_logs(args.log_dir)
    if not train_logs:
        print(f"no training log under {args.log_dir}", file=sys.stderr)
        return 1

    train_text = read_text(train_logs)
    smi_text = read_text(smi_logs) if smi_logs else ""
    env_text = read_optional(os.path.join(args.log_dir, "env.json"))
    run_cfg = load_run_json(args.log_dir)

    metrics = None
    if run_cfg.get("framework") == FRAMEWORK_MEGATRON_BRIDGE or re.search(
        r"iteration\s+\d+/\s*\d+\s+\|.*?lm loss:", train_text
    ):
        metrics = parse_megatron_bridge(train_text + "\n" + env_text, env_text, run_cfg)

    if metrics is None:
        lf_dir = os.path.join(args.log_dir, "llama_factory_output")
        args_text = (
            read_optional(os.path.join(lf_dir, "train_args.yaml"))
            or read_optional(os.path.join(args.log_dir, "train_args.yaml"))
        )
        state_text = (
            read_optional(os.path.join(lf_dir, "trainer_state.json"))
            or read_optional(os.path.join(args.log_dir, "trainer_state.json"))
        )
        metrics = parse_llamafactory(train_text, args_text, state_text, env_text)

    if not metrics or metrics.get("iter/s") is None or metrics.get("last_loss") is None:
        print(f"failed to parse sft metrics from {train_logs}", file=sys.stderr)
        return 1

    metrics["Model"] = model_name(args.log_dir)
    metrics["max_memory_mib"] = max_memory_mib(smi_text)
    if metrics["max_memory_mib"] is None:
        print("smi log missing, max_memory_mib is null", file=sys.stderr)

    result = to_result(metrics)
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    print(text, end="")

    with open(os.path.join(args.log_dir, "result.json"), "w", encoding="utf-8") as f:
        f.write(text)

    loss_payload = {
        "model": result.get("model"),
        "steps": result.get("steps"),
        "last_loss": result.get("last_loss"),
        "curve": metrics.get("loss_curve") or [],
    }
    with open(os.path.join(args.log_dir, "loss.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(loss_payload, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
