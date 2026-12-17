#!/bin/bash
# Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# L0 smoke benchmark: DeepSeek-V3 with 3 steps and mock data.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export RUN_ID="${RUN_ID:-deepseek_v3_L0}"
export TRAIN_STEPS="${TRAIN_STEPS:-3}"
export USE_MOCK_DATA="${USE_MOCK_DATA:-true}"
export DATASET="${DATASET:-unused}"
export TOKENIZER_PATH="${TOKENIZER_PATH:?set TOKENIZER_PATH to the local DeepSeek-V3 tokenizer directory}"

exec bash "${SCRIPT_DIR}/pretrain_deepseek_v3_l1.sh"
