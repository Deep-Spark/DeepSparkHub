#!/bin/bash
# Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# Case: GLM-4.7-Flash 2L SFT with LLaMA-Factory.
set -euo pipefail

FRAMEWORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SFT_ROOT="${SFT_ROOT:-${FRAMEWORK_DIR}}"
export SFT_ROOT

# shellcheck source=lib/env_var.sh
source "${SFT_ROOT}/lib/env_var.sh"
# shellcheck source=lib/lf_run.sh
source "${SFT_ROOT}/lib/lf_run.sh"

CASE_ID=glm47_2l
WEIGHT_NAME=${WEIGHT_NAME:-GLM-4.7-Flash-2L}
MODE=${MODE:?MODE must be full or lora}
BACKEND=transformers

case "${MODE}" in
    full) GPUS_PER_NODE=${GPUS_PER_NODE:-4} ;;
    lora) GPUS_PER_NODE=${GPUS_PER_NODE:-4} ;;
    *) echo "ERROR: MODE=${MODE}; expected full or lora" >&2; exit 1 ;;
esac

export CASE_DIR="${FRAMEWORK_DIR}/configs"
export CASE_ID WEIGHT_NAME MODE BACKEND GPUS_PER_NODE

lf_run_case
