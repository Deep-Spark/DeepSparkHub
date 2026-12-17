#!/bin/bash
# Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# Case: DeepSeek-V4-Flash-0731 (first 4 layers) PEFT with Megatron-Bridge.
#
# Weights are the DeepSeek-V4-Flash-0731 HF checkpoint trimmed to 4 layers
# (DeepSeek-V4-Flash-0731-4L). This is a different checkpoint from the
# DeepSeek-V4-Flash-4L-E32 weights used by the LLaMA-Factory recipe.
#
# Frozen protocol (aligned with the upstream bridge deepseek_v4 4L PEFT path):
#   recipe: deepseek_v4_flash_no_mtp_peft_config (registered locally by
#           dsv4_mbridge_adapt.py, no changes to the installed bridge package)
#   parallel: TP1 x PP1 x EP16 (=16), unpacked (no packing)
#   data: local SQuAD parquet (schema_adapter=squad)
#   flow: HF -> Megatron import (if needed) -> PEFT (lora|dora)
set -euo pipefail

CASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SFT_ROOT="${SFT_ROOT:-${CASE_DIR}}"
export SFT_ROOT CASE_DIR

# shellcheck source=lib/env_var.sh
source "${SFT_ROOT}/lib/env_var.sh"
# shellcheck source=lib/mb_run.sh
source "${SFT_ROOT}/lib/mb_run.sh"

CASE_ID=deepseek_v4_flash
WEIGHT_NAME=${WEIGHT_NAME:-DeepSeek-V4-Flash-0731-4L}
MODE=${MODE:?MODE must be lora or dora}
FRAMEWORK=megatron-bridge
RECIPE_NAME=${RECIPE_NAME:-deepseek_v4_flash_no_mtp_peft_config}
STEP_FUNC=${STEP_FUNC:-gpt_step}

GPUS_PER_NODE=${GPUS_PER_NODE:-16}
TP=${TP:-1}
PP=${PP:-1}
EP=${EP:-16}
CP=${CP:-1}
SEQ_LENGTH=${SEQ_LENGTH:-4096}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-${GPUS_PER_NODE}}
TRAIN_STEPS=${TRAIN_STEPS:-30}
LR=${LR:-2e-4}
MIN_LR=${MIN_LR:-5e-5}
LR_WARMUP_ITERS=${LR_WARMUP_ITERS:-1}
EVAL_INTERVAL=${EVAL_INTERVAL:-10000}
EVAL_ITERS=${EVAL_ITERS:-0}
DO_TEST=${DO_TEST:-false}
SAVE_CKPT=${SAVE_CKPT:-0}
DO_IMPORT=${DO_IMPORT:-1}

# The DSv4 sparse attention path rejects packed sequences; use local SQuAD parquet.
DATASET_DIR=${DATASET_DIR:-${SQUAD_DIR:-/data/datasets/squad}}
DATASET_REQUIRE_FILE=${DATASET_REQUIRE_FILE:-train.parquet}

# Resolve the HF path early for the DSv4 recipe env hook.
MODEL_WEIGHTS_DIR=${MODEL_WEIGHTS_DIR:-/data/model-weights}
MODEL_PATH=${MODEL_PATH:-${MODEL_WEIGHTS_DIR}/${WEIGHT_NAME}}
export DEEPSEEK_V4_FLASH_HF_PATH="${MODEL_PATH}"
# sitecustomize.py in this directory installs the DSv4 adapter in torchrun
# workers so the shared launcher scripts stay unchanged.
export PYTHONPATH="${CASE_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

# Model-specific Hydra overrides (kept out of the shared mb_run.sh).
EXTRA_MB_ARGS="${EXTRA_MB_ARGS:-} \
dataset.hf_dataset.dataset_name=null \
dataset.hf_dataset.path_or_dataset=${DATASET_DIR} \
dataset.hf_dataset.schema_adapter=squad \
model.recompute_granularity=null \
model.recompute_modules=null \
optimizer.min_lr=${MIN_LR} \
scheduler.lr_decay_style=cosine"
# The recipe default layout is PP=4; with PP=1 clear the virtual PP layout.
if [ "${PP}" = "1" ]; then
    EXTRA_MB_ARGS="${EXTRA_MB_ARGS} \
model.pipeline_model_parallel_layout=null \
model.virtual_pipeline_model_parallel_size=null"
fi

# DSv4 needs Hadamard transform replacement on this stack.
EXTRA_RECIPE_ARGS="${EXTRA_RECIPE_ARGS:---replace-hadamard-transform}"

export CASE_DIR CASE_ID WEIGHT_NAME MODE FRAMEWORK RECIPE_NAME STEP_FUNC
export GPUS_PER_NODE TP PP EP CP
export SEQ_LENGTH MICRO_BATCH_SIZE GLOBAL_BATCH_SIZE TRAIN_STEPS
export LR MIN_LR LR_WARMUP_ITERS EVAL_INTERVAL EVAL_ITERS DO_TEST SAVE_CKPT DO_IMPORT
export MODEL_WEIGHTS_DIR MODEL_PATH DATASET_DIR DATASET_REQUIRE_FILE
export EXTRA_MB_ARGS EXTRA_RECIPE_ARGS

mb_run_case
