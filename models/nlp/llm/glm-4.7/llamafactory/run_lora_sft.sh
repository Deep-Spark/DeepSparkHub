#!/bin/bash
# Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# Job: GLM-4.7-Flash 2L LoRA SFT (LLaMA-Factory, Transformers + DeepSpeed).
set -euo pipefail

FRAMEWORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -z "${MODEL_PATH:-}" ] && [ -z "${MODEL_WEIGHTS_DIR:-}" ]; then
    echo "ERROR: set MODEL_PATH, or set MODEL_WEIGHTS_DIR and WEIGHT_NAME." >&2
    exit 2
fi
if [ -z "${DATASET_DIR:-}" ]; then
    echo "ERROR: set DATASET_DIR to a LLaMA-Factory dataset directory containing dataset_info.json." >&2
    exit 2
fi

export MODE=lora
export MODEL_TAG="${MODEL_TAG:-glm47_2l_lora}"
export GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
export TRAIN_STEPS="${TRAIN_STEPS:-30}"

exec bash "${FRAMEWORK_DIR}/case.sh"
