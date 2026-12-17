#!/bin/bash
# Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# L1 benchmark: Qwen2.5-7B dense bf16 pretraining with 28 layers.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MEGATRON_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PRETRAIN_ROOT="${MEGATRON_DIR}"
export JOB_CONFIG="${JOB_CONFIG:-${MEGATRON_DIR}/configs/pretrain_qwen2_5_7b_l1.yaml}"

export TOKENIZER_PATH="${TOKENIZER_PATH:?set TOKENIZER_PATH to the local Qwen2.5 tokenizer directory}"
export DATASET="${DATASET:-unused}"
if [ "${USE_MOCK_DATA:-false}" != "true" ] && [ "${DATASET}" = "unused" ]; then
    echo "ERROR: set DATASET, or run the L0 script with USE_MOCK_DATA=true." >&2
    exit 2
fi

# shellcheck source=../lib/env_var.sh
source "${MEGATRON_DIR}/lib/env_var.sh" || exit $?

LAUNCH_ENV=$(python3 -m llm_train_bench.cli config prepare "${JOB_CONFIG}" \
    --workdir "${WORKDIR}") || exit $?
eval "${LAUNCH_ENV}"

# shellcheck source=../lib/train_case.sh
source "${MEGATRON_DIR}/lib/train_case.sh"
run_pretrain
