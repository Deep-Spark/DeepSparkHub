#!/bin/bash
# Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Run one Megatron-Bridge case; writes env.json / run.json / result.json / loss.json.
#
# Generic orchestration only. Model-specific knobs belong in cases/.../case.sh:
#   RECIPE_NAME, parallel defaults, EXTRA_MB_ARGS, EXTRA_RECIPE_ARGS, model env exports.
#
# Inputs (set by case.sh / job):
#   CASE_DIR, CASE_ID, WEIGHT_NAME   case identity (required)
#   MODE                             peft scheme, e.g. lora | dora (required)
#   RECIPE_NAME                      bridge recipe name (required)
#   GPUS_PER_NODE, TP, PP, EP, CP    parallel (case must set sensible defaults)
#   TRAIN_STEPS, SEQ_LENGTH, ...     training knobs (optional; see below)
#   EXTRA_MB_ARGS                    extra Hydra overrides, space-separated (optional)
#   EXTRA_RECIPE_ARGS                extra run_recipe.py flags (optional)
#   STEP_FUNC                        run_recipe --step_func (default gpt_step)
#   DO_IMPORT                        1 to run HF->Megatron import when needed (default 1)
#
# Paths (job / env override):
#   MODEL_PATH / MODEL_WEIGHTS_DIR   HF model (import + tokenizer source)
#   DATASET_DIR                      dataset root; optional DATASET_REQUIRE_FILE under it
#   WORKSPACE / MEGATRON_DIR         imported Megatron ckpt root
#   SKIP_IMPORT / FORCE_IMPORT       control import phase
#
# Launcher scripts come from the installable package (llm_train_bench/mbridge/),
# not from a megatron-bridge git checkout. Override MB_RUN_RECIPE /
# MB_RUN_CONVERSION only if needed.

mb_cli() {
    if command -v llm-train-bench >/dev/null 2>&1; then
        llm-train-bench "$@"
    else
        python3 -m llm_train_bench "$@"
    fi
}

mb_setup_stack() {
    # APIs from the preinstalled env; launcher scripts from llm_train_bench.
    if ! python3 -c "import ixmegatron, megatron.bridge" >/dev/null 2>&1; then
        echo "错误：当前环境缺少 ixmegatron / megatron.bridge（请用已配好的训练环境）" >&2
        return 1
    fi

    local dump
    if ! dump=$(mb_cli paths --format shell 2>/dev/null); then
        echo "错误：找不到 llm_train_bench 包：先在仓库根执行 pip3 install -e ." >&2
        return 1
    fi
    eval "${dump}"
    if [ ! -f "${MB_RUN_RECIPE:-}" ] || [ ! -f "${MB_RUN_CONVERSION:-}" ]; then
        echo "错误：包内缺少 mbridge 入口脚本（MB_RUN_RECIPE / MB_RUN_CONVERSION）" >&2
        return 1
    fi
    export MB_RUN_RECIPE MB_RUN_CONVERSION
}

mb_run_case() {
    local mode="${MODE:?MODE is required}"
    local recipe="${RECIPE_NAME:?RECIPE_NAME is required}"
    local framework="${FRAMEWORK:-megatron-bridge}"
    local step_func="${STEP_FUNC:-gpt_step}"
    local case_id="${CASE_ID:?CASE_ID is required}"
    local weight_name="${WEIGHT_NAME:?WEIGHT_NAME is required}"

    mb_setup_stack || return 1

    local weights_dir="${MODEL_WEIGHTS_DIR:-/data/model-weights}"
    local hf_model="${MODEL_PATH:-${weights_dir}/${weight_name}}"
    local dataset_dir="${DATASET_DIR:-}"
    if [ ! -d "${hf_model}" ]; then
        echo "错误：HF 模型目录不存在 ${hf_model}（可设 MODEL_PATH 或 MODEL_WEIGHTS_DIR）" >&2
        return 1
    fi
    if [ -n "${DATASET_DIR:-}" ] && [ -n "${DATASET_REQUIRE_FILE:-}" ]; then
        if [ ! -f "${dataset_dir}/${DATASET_REQUIRE_FILE}" ]; then
            echo "错误：数据集缺少 ${dataset_dir}/${DATASET_REQUIRE_FILE}（可设 DATASET_DIR）" >&2
            return 1
        fi
    fi

    local tp="${TP:?TP is required}"
    local pp="${PP:?PP is required}"
    local ep="${EP:?EP is required}"
    local cp="${CP:?CP is required}"
    local gpus="${GPUS_PER_NODE:?GPUS_PER_NODE is required}"
    local world_size=$((tp * pp * ep * cp))
    if [ "${world_size}" -ne "${gpus}" ]; then
        echo "错误：WORLD_SIZE(TP×PP×EP×CP=${world_size}) != GPUS_PER_NODE(${gpus})" >&2
        return 1
    fi

    local seq_length="${SEQ_LENGTH:?SEQ_LENGTH is required}"
    local train_steps="${TRAIN_STEPS:?TRAIN_STEPS is required}"
    local micro_batch="${MICRO_BATCH_SIZE:-1}"
    local global_batch="${GLOBAL_BATCH_SIZE:-${gpus}}"
    local lr="${LR:-1e-4}"
    local lr_warmup="${LR_WARMUP_ITERS:-1}"
    local eval_interval="${EVAL_INTERVAL:-10000}"
    local eval_iters="${EVAL_ITERS:-0}"
    local do_test="${DO_TEST:-false}"
    local log_interval="${LOG_INTERVAL:-1}"
    local save_ckpt="${SAVE_CKPT:-0}"
    local do_import="${DO_IMPORT:-1}"

    local model_tag="${MODEL_TAG:-${case_id}_${mode}}"
    local log_dir="${LOG_DIR:-${SFT_ROOT}/train_log_$(date +%m%d%H%M%S)_${model_tag}}"
    mkdir -p "${log_dir}"

    local workspace="${WORKSPACE:-${SFT_ROOT}/.workdir/mbridge_${case_id}}"
    mkdir -p "${workspace}"
    local megatron_dir="${MEGATRON_DIR:-${workspace}/models/${weight_name}}"
    local pretrained_ckpt="${PRETRAINED_CKPT:-${megatron_dir}/iter_0000000}"

    local master_addr="${MASTER_ADDR:-127.0.0.1}"
    local master_port="${MASTER_PORT:-29572}"
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((gpus - 1)))}"
    # Recipe env_vars use setdefault; an empty value blocks expandable_segments.
    export PYTORCH_CUDA_ALLOC_CONF=
    export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
    export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
    export TORCH_NCCL_AVOID_RECORD_STREAMS=1
    export PYTHONUNBUFFERED=1

    if ! command -v python3-config >/dev/null 2>&1 && command -v python3.12-config >/dev/null 2>&1; then
        local pycfg_bin
        pycfg_bin=$(mktemp -d)
        ln -s "$(command -v python3.12-config)" "${pycfg_bin}/python3-config"
        export PATH="${pycfg_bin}:${PATH}"
        trap 'rm -rf "'"${pycfg_bin}"'"' EXIT
    fi

    local -a save_overrides
    if [ "${save_ckpt}" = "1" ]; then
        local ckpt_dir="${CHECKPOINT_DIR:-${workspace}/results/${case_id}_${mode}/checkpoints}"
        save_overrides=(
            "checkpoint.save=${ckpt_dir}"
            "checkpoint.save_interval=${SAVE_INTERVAL:-300}"
            "checkpoint.most_recent_k=${KEEP_CKPTS:-1}"
        )
    else
        save_overrides=(checkpoint.save=null checkpoint.load=null)
    fi

    local -a cli_overrides=(
        "model.seq_length=${seq_length}"
        "dataset.seq_length=${seq_length}"
        "train.train_iters=${train_steps}"
        "train.global_batch_size=${global_batch}"
        "train.micro_batch_size=${micro_batch}"
        "optimizer.lr=${lr}"
        "scheduler.lr_warmup_iters=${lr_warmup}"
        "scheduler.lr_decay_iters=${train_steps}"
        "validation.eval_interval=${eval_interval}"
        "validation.eval_iters=${eval_iters}"
        "checkpoint.pretrained_checkpoint=${pretrained_ckpt}"
        "${save_overrides[@]}"
        "checkpoint.load_optim=false"
        "checkpoint.finetune=true"
        "logger.log_interval=${log_interval}"
        "logger.tensorboard_dir=null"
        "logger.wandb_project=null"
        "model.tensor_model_parallel_size=${tp}"
        "model.pipeline_model_parallel_size=${pp}"
        "model.expert_model_parallel_size=${ep}"
        "model.context_parallel_size=${cp}"
        "tokenizer.tokenizer_model=${hf_model}"
        "dataset.do_test=${do_test}"
    )
    local -a extra_mb_args=()
    # shellcheck disable=SC2206
    read -ra extra_mb_args <<< "${EXTRA_MB_ARGS:-}"
    cli_overrides+=(${extra_mb_args[@]+"${extra_mb_args[@]}"})

    local -a extra_recipe_args=()
    # shellcheck disable=SC2206
    read -ra extra_recipe_args <<< "${EXTRA_RECIPE_ARGS:-}"

    python3 - <<PY
import json, os
payload = {
    "framework": "${framework}",
    "finetuning_type": "${mode}",
    "recipe": "${recipe}",
    "hf_model": "${hf_model}",
    "pretrained_checkpoint": "${pretrained_ckpt}",
    "dataset_dir": "${dataset_dir}",
    "tp": ${tp},
    "pp": ${pp},
    "ep": ${ep},
    "cp": ${cp},
    "gpus_per_node": ${gpus},
    "world_size": ${world_size},
    "seq_length": ${seq_length},
    "train_iters": ${train_steps},
    "global_batch_size": ${global_batch},
    "micro_batch_size": ${micro_batch},
}
path = os.path.join("${log_dir}", "run.json")
with open(path, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2, ensure_ascii=False)
    f.write("\n")
PY

    set +e
    python3 "${SFT_ROOT}/lib/dump_env.py" "${log_dir}"
    set -e

    ixsmi -i "${CUDA_VISIBLE_DEVICES}" --query-gpu=timestamp,memory.used,memory.total \
        --format=csv --lms 1250 > "${log_dir}/smi.log" &
    SMI_PID=$!
    stop_smi() {
        if [ -n "${SMI_PID:-}" ] && kill -0 "${SMI_PID}" 2>/dev/null; then
            kill "${SMI_PID}" 2>/dev/null || true
            wait "${SMI_PID}" 2>/dev/null || true
        fi
    }
    trap stop_smi EXIT

    local -a distributed_args=(
        --nproc_per_node "${gpus}"
        --nnodes 1
        --node_rank 0
        --master_addr "${master_addr}"
        --master_port "${master_port}"
    )

    local train_rc=0
    if [ "${do_import}" = "1" ]; then
        local need_import=0
        if [ "${SKIP_IMPORT:-0}" != "1" ]; then
            if [ "${FORCE_IMPORT:-0}" = "1" ] || [ ! -e "${pretrained_ckpt}/.metadata" ]; then
                need_import=1
            elif [ -f "${pretrained_ckpt}/run_config.yaml" ]; then
                local ckpt_ep
                ckpt_ep=$(python3 -c "
import re, sys
t = open(sys.argv[1]).read()
m = re.search(r'expert_model_parallel_size:\s*(\d+)', t)
print(m.group(1) if m else '')
" "${pretrained_ckpt}/run_config.yaml")
                if [ -n "${ckpt_ep}" ] && [ "${ckpt_ep}" != "${ep}" ]; then
                    echo "Phase 1: ckpt EP=${ckpt_ep} != train EP=${ep}; re-importing."
                    need_import=1
                fi
            fi
        fi

        if [ "${need_import}" = "1" ]; then
            echo "Phase 1: importing ${hf_model} -> ${megatron_dir} (TP=${tp} PP=${pp} EP=${ep})"
            mkdir -p "${megatron_dir}"
            set +e
            torchrun "${distributed_args[@]}" \
                -m ixmegatron.bridge_launcher \
                "${MB_RUN_CONVERSION}" import \
                --device gpu \
                --hf-model "${hf_model}" \
                --megatron-path "${megatron_dir}" \
                --tp "${tp}" --pp "${pp}" --ep "${ep}" \
                --torch-dtype bfloat16 \
                --trust-remote-code \
                --overwrite \
                2>&1 | tee "${log_dir}/${model_tag}_import_node0.log"
            train_rc=${PIPESTATUS[0]}
            set -e
            if [ "${train_rc}" -ne 0 ]; then
                stop_smi
                trap - EXIT
                return "${train_rc}"
            fi
        else
            echo "Phase 1: base checkpoint already present at ${pretrained_ckpt} - skipping import."
        fi

        if [ ! -e "${pretrained_ckpt}/.metadata" ]; then
            echo "错误：训练需要预训练 base：${pretrained_ckpt}" >&2
            stop_smi
            trap - EXIT
            return 1
        fi
    fi

    echo "Phase 2: run_recipe.py --mode ${mode} (${recipe})"
    set +e
    torchrun "${distributed_args[@]}" \
        -m ixmegatron.bridge_launcher \
        "${MB_RUN_RECIPE}" \
        ${extra_recipe_args[@]+"${extra_recipe_args[@]}"} \
        --recipe "${recipe}" \
        --step_func "${step_func}" \
        --mode "${mode}" \
        "${cli_overrides[@]}" \
        2>&1 | tee "${log_dir}/${model_tag}_node0.log"
    train_rc=${PIPESTATUS[0]}
    set -e

    stop_smi
    trap - EXIT

    set +e
    python3 "${SFT_ROOT}/lib/get_data.py" "${log_dir}"
    local parse_rc=$?
    set -e

    if [ "${train_rc}" -ne 0 ]; then
        return "${train_rc}"
    fi
    return "${parse_rc}"
}
