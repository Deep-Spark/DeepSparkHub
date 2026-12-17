#!/bin/bash
# Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# Job: DeepSeek-V4-Flash 4L LoRA PEFT (Megatron-Bridge recipe).
set -euo pipefail

FRAMEWORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODE=lora
export MODEL_WEIGHTS_DIR="${MODEL_WEIGHTS_DIR:-/data/model-weights}"
export WEIGHT_NAME="${WEIGHT_NAME:-DeepSeek-V4-Flash-0731-4L}"
export DATASET_DIR="${DATASET_DIR:-${SQUAD_DIR:-/data/datasets/squad}}"
export GPUS_PER_NODE="${GPUS_PER_NODE:-16}"
export TRAIN_STEPS="${TRAIN_STEPS:-30}"
export MODEL_TAG="${MODEL_TAG:-deepseek_v4_flash_4l_mbridge_lora}"

exec bash "${FRAMEWORK_DIR}/case.sh"
