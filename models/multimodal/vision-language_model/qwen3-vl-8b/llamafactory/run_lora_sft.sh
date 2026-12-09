#!/bin/bash
# Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

FRAMEWORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -z "${MODEL_PATH:-}" ]; then
    echo "ERROR: set MODEL_PATH to the local Qwen3-VL-8B-Instruct weight directory." >&2
    exit 2
fi
if [ -z "${DATASET_DIR:-}" ]; then
    echo "ERROR: set DATASET_DIR to a LLaMA-Factory dataset directory containing dataset_info.json." >&2
    exit 2
fi

export MODE="lora"
export MODEL_TAG="${MODEL_TAG:-qwen3_vl_8b_lora}"
export GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
export TRAIN_STEPS="${TRAIN_STEPS:-30}"

exec bash "${FRAMEWORK_DIR}/case.sh"
