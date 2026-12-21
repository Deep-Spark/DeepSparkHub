# Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# Case: ERNIE-4.5-300B-A47B-4L SFT with LLaMA-Factory.
set -euo pipefail

FRAMEWORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SFT_ROOT="${SFT_ROOT:-${FRAMEWORK_DIR}}"
export SFT_ROOT

# shellcheck source=lib/env_var.sh
source "${SFT_ROOT}/lib/env_var.sh"
# shellcheck source=lib/lf_run.sh
source "${SFT_ROOT}/lib/lf_run.sh"

CASE_ID=ernie_4l
WEIGHT_NAME=${WEIGHT_NAME:-ERNIE-4.5-300B-A47B-4L}
MODE=${MODE:?MODE must be full or lora}
BACKEND=transformers

case "${MODE}" in
    full) GPUS_PER_NODE=${GPUS_PER_NODE:-16} ;;
    lora) GPUS_PER_NODE=${GPUS_PER_NODE:-4} ;;
    *) echo "ERROR: MODE=${MODE}; expected full or lora" >&2; exit 1 ;;
esac

export PYTORCH_ALLOC_CONF=max_split_size_mb:1024

export CASE_DIR="${FRAMEWORK_DIR}/configs"
export CASE_ID WEIGHT_NAME MODE BACKEND GPUS_PER_NODE

lf_run_case
