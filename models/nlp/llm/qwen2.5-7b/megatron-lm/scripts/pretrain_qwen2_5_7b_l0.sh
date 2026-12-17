#!/bin/bash
# Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# L0 smoke benchmark: Qwen2.5-7B with 5 steps and mock data.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MEGATRON_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

export RUN_ID="${RUN_ID:-qwen2_5_7b_L0}"
export TRAIN_STEPS="${TRAIN_STEPS:-5}"
export USE_MOCK_DATA="${USE_MOCK_DATA:-true}"
export DATASET="${DATASET:-unused}"
export TOKENIZER_PATH="${TOKENIZER_PATH:?set TOKENIZER_PATH to the local Qwen2.5 tokenizer directory}"

exec bash "${SCRIPT_DIR}/pretrain_qwen2_5_7b_l1.sh"
