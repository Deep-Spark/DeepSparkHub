#!/bin/bash
# Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Run one LLaMA-Factory case; writes env.json / result.json / loss.json into LOG_DIR.
#
# Inputs (set by case.sh / job):
#   CASE_DIR, CASE_ID, WEIGHT_NAME   case identity (required)
#   MODE                             full | lora (required)
#   BACKEND                          transformers (fixed by the case directory)
#   GPUS_PER_NODE                    cards used on this node (required)
#   TRAIN_STEPS                      overrides max_steps in the yaml (optional)
#   EXTRA_LF_ARGS                    extra "key=value ..." forwarded to llamafactory-cli (optional)

lf_run_case() {
    local backend="${BACKEND:?BACKEND is required}"
    local mode="${MODE:?MODE (full|lora) is required}"
    local cfg="${CASE_DIR}/${mode}.yaml"

    if [ "${backend}" != "transformers" ]; then
        echo "错误：BACKEND=${backend} 暂不支持（当前仅 transformers）" >&2
        return 1
    fi
    if [ ! -f "${cfg}" ]; then
        echo "错误：缺少配置 ${cfg}" >&2
        return 1
    fi
    if ! command -v llamafactory-cli > /dev/null 2>&1; then
        echo "错误：未找到 llamafactory-cli" >&2
        return 1
    fi

    local weights_dir="${MODEL_WEIGHTS_DIR:-}"
    local model_path="${MODEL_PATH:-}"
    if [ -z "${model_path}" ] && [ -n "${weights_dir}" ]; then
        model_path="${weights_dir}/${WEIGHT_NAME}"
    fi
    local dataset_dir="${DATASET_DIR:-}"
    if [ -z "${model_path}" ]; then
        echo "错误：请设置 MODEL_PATH，或同时设置 MODEL_WEIGHTS_DIR 与 WEIGHT_NAME" >&2
        return 1
    fi
    if [ ! -e "${model_path}" ]; then
        echo "错误：模型权重不存在 ${model_path}" >&2
        return 1
    fi
    if [ -z "${dataset_dir}" ]; then
        echo "错误：请设置 DATASET_DIR（需要包含 dataset_info.json）" >&2
        return 1
    fi
    if [ ! -f "${dataset_dir}/dataset_info.json" ]; then
        echo "错误：${dataset_dir}/dataset_info.json 不存在" >&2
        return 1
    fi

    local nnodes="${NNODES:-1}"
    local node_rank="${NODE_RANK:-0}"
    local master_addr="${MASTER_ADDR:-127.0.0.1}"
    local master_port="${MASTER_PORT:-29500}"
    local gpus="${GPUS_PER_NODE:?GPUS_PER_NODE is required}"
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((gpus - 1)))}"

    local model_tag="${MODEL_TAG:-${CASE_ID}_${mode}}"
    local log_dir="${LOG_DIR:-${SFT_ROOT}/train_log_$(date +%m%d%H%M%S)_${model_tag}}"
    local lf_out="${log_dir}/llama_factory_output"
    local run_out="${OUTPUT_DIR:-${SFT_ROOT}/saves}/${model_tag}"
    mkdir -p "${log_dir}" "${lf_out}"

    local -a overrides=(
        "dataset_dir=${dataset_dir}"
        "model_name_or_path=${model_path}"
        "output_dir=${run_out}"
    )
    if [ -n "${TRAIN_STEPS:-}" ]; then
        overrides+=("max_steps=${TRAIN_STEPS}")
    fi
    local -a extra_args=()
    read -ra extra_args <<< "${EXTRA_LF_ARGS:-}"
    overrides+=(${extra_args[@]+"${extra_args[@]}"})

    {
        cat "${cfg}"
        printf '%s\n' "${overrides[@]}" | sed 's/=/: /'
    } > "${lf_out}/train_args.yaml"

    set +e
    python3 "${SFT_ROOT}/lib/dump_env.py" "${log_dir}"
    set -e

    ixsmi -i "${CUDA_VISIBLE_DEVICES}" --query-gpu=timestamp,memory.used,memory.total \
        --format=csv --lms 1250 > "${log_dir}/smi.log" &
    SMI_PID=$!
    stop_smi() {
        if [ -n "${SMI_PID:-}" ] && kill -0 "${SMI_PID}" 2> /dev/null; then
            kill "${SMI_PID}" 2> /dev/null || true
            wait "${SMI_PID}" 2> /dev/null || true
        fi
    }
    trap stop_smi EXIT

    cd "${CASE_DIR}"
    set +e
    FORCE_TORCHRUN=1 NPROC_PER_NODE="${gpus}" NNODES="${nnodes}" NODE_RANK="${node_rank}" \
        MASTER_ADDR="${master_addr}" MASTER_PORT="${master_port}" \
        llamafactory-cli train "${cfg}" "${overrides[@]}" \
        2>&1 | tee "${log_dir}/${model_tag}_node${node_rank}.log"
    local train_rc=${PIPESTATUS[0]}
    set -e

    stop_smi
    trap - EXIT

    local f
    for f in trainer_state.json train_results.json training_loss.png; do
        if [ -f "${run_out}/${f}" ]; then
            cp "${run_out}/${f}" "${lf_out}/"
        fi
    done
    if [ -f "${run_out}/all_results.json" ]; then
        python3 -c '
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    data = json.load(f)
data.pop("total_flos", None)
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4, sort_keys=True)
    f.write("\n")
' "${run_out}/all_results.json" "${log_dir}/all_results.json"
    fi
    if [ "${KEEP_OUTPUT:-0}" != 1 ] && [ -n "${model_tag}" ]; then
        rm -rf "${run_out}"
    fi

    set +e
    python3 "${SFT_ROOT}/lib/get_data.py" "${log_dir}"
    local parse_rc=$?
    set -e

    if [ "${train_rc}" -ne 0 ]; then
        return "${train_rc}"
    fi
    return "${parse_rc}"
}
