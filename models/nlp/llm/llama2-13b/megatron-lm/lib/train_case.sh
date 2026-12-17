#!/bin/bash
# Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

if [ -z "${PRETRAIN_ROOT:-}" ]; then
    echo "错误：调用 lib/train_case.sh 前需先设置 PRETRAIN_ROOT" >&2
    exit 1
fi

# case 通常已 source 过 env_var.sh（为了拿 WORKDIR 拷 ixte yaml），这里只在没做过时补。
if [ -z "${WORKDIR:-}" ]; then
    # shellcheck source=./env_var.sh
    source "${PRETRAIN_ROOT}/lib/env_var.sh" || exit $?
fi

if [ -z "${MODEL_TAG:-}" ]; then
    echo "错误：case 未设置 MODEL_TAG" >&2
    exit 1
fi

LOG_DIR=${LOG_DIR:-"${PRETRAIN_ROOT}/.train_log/train_log_$(date +%m%d%H%M%S)_${MODEL_TAG}"}
mkdir -p "${LOG_DIR}"
export LOG_DIR

set +e
python3 "${PRETRAIN_ROOT}/lib/dump_env.py" "${LOG_DIR}"
set -e

_DEFAULT_INITIALIZATION_ARGS="
    --init-method-std 0.02 \
    --seed 1234
"

_DEFAULT_REGULARIZATION_ARGS="
    --attention-dropout 0.0 \
    --hidden-dropout 0.0 \
    --weight-decay 0.1 \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
    --clip-grad 1.0
"

_DEFAULT_LEARNING_RATE_ARGS="
    --lr 3e-4 \
    --lr-decay-style constant \
"

_DEFAULT_LOGGING_ARGS="
    --log-interval 1 \
    --timing-log-level 1 \
"

run_pretrain() {
    local train_rc parse_rc vpp_args mega_args smi_pid
    local -a launch_args

    if [ -n "${MEGATRON_ARGS_FILE:-}" ]; then
        # 配置驱动：参数由 llm-train-bench config prepare 生成，一行一个，不再分词。
        if [ ! -f "${MEGATRON_ARGS_FILE}" ]; then
            echo "错误：MEGATRON_ARGS_FILE 不存在: ${MEGATRON_ARGS_FILE}" >&2
            exit 1
        fi
        mapfile -t launch_args < "${MEGATRON_ARGS_FILE}"
        cp "${MEGATRON_ARGS_FILE}" "${LOG_DIR}/megatron_args.txt"
        # 理论 FLOPs 供 get_data.py 算 MFU。
        if [ -n "${MODEL_FLOPS_FILE:-}" ] && [ -f "${MODEL_FLOPS_FILE}" ]; then
            cp "${MODEL_FLOPS_FILE}" "${LOG_DIR}/model_flops.json"
        fi
    else
        if [ -z "${NETWORK_ARGS:-}" ] || [ -z "${DATA_ARGS:-}" ]; then
            echo "错误：case 必须设置 NETWORK_ARGS 与 DATA_ARGS" >&2
            exit 1
        fi

        # VPP：每 stage 层数 = NUM_LAYERS / (PP * VPP)
        vpp_args=""
        if [ -n "${VPP:-}" ]; then
            if (( NUM_LAYERS % (PP * VPP) != 0 )); then
                echo "错误：NUM_LAYERS=${NUM_LAYERS} 不能被 PP×VPP=$((PP * VPP)) 整除" >&2
                exit 1
            fi
            vpp_args="--num-layers-per-virtual-pipeline-stage $((NUM_LAYERS / (PP * VPP)))"
            echo "VPP=${VPP} → --num-layers-per-virtual-pipeline-stage $((NUM_LAYERS / (PP * VPP)))"
        fi

        mega_args="${IXMEGA_ARGS:-}"

        # shellcheck disable=SC2206  # 这些变量本就依赖分词
        launch_args=(
            ${TRAINING_ARGS}
            ${vpp_args}
            ${mega_args}
            ${MIXED_PRECISION_ARGS:-}
            ${DATA_ARGS}
            ${NETWORK_ARGS}
            ${INITIALIZATION_ARGS:-${_DEFAULT_INITIALIZATION_ARGS}}
            ${REGULARIZATION_ARGS:-${_DEFAULT_REGULARIZATION_ARGS}}
            ${LEARNING_RATE_ARGS:-${_DEFAULT_LEARNING_RATE_ARGS}}
            ${LOGGING_ARGS:-${_DEFAULT_LOGGING_ARGS}}
            ${EXTRA_TRAINING_ARGS:-}
        )
    fi

    cd "${WORKDIR}"

    ixsmi --query-gpu=timestamp,memory.used,memory.total --format=csv --lms 1250 \
        > "${LOG_DIR}/smi.log" &
    smi_pid=$!
    _stop_smi() {
        if kill -0 "${smi_pid}" 2>/dev/null; then
            kill "${smi_pid}" 2>/dev/null || true
            wait "${smi_pid}" 2>/dev/null || true
        fi
    }
    trap _stop_smi EXIT

    set +e
    torchrun \
        --nproc_per_node "${GPUS_PER_NODE}" \
        --nnodes "${NNODES}" \
        --node_rank "${NODE_RANK:-0}" \
        --master_addr "${MASTER_ADDR}" \
        --master_port "${MASTER_PORT}" \
        -m ixmegatron.megatron_launcher \
        "${launch_args[@]}" \
        2>&1 | tee "${LOG_DIR}/${MODEL_TAG}_node0.log"
    train_rc=${PIPESTATUS[0]}
    set -e

    _stop_smi
    trap - EXIT

    set +e
    python3 "${PRETRAIN_ROOT}/lib/get_data.py" "${LOG_DIR}"
    parse_rc=$?
    set -e

    if [ "${train_rc}" -ne 0 ]; then
        exit "${train_rc}"
    fi
    exit "${parse_rc}"
}
