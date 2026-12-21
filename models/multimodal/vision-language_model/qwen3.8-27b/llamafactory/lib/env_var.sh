#!/bin/bash
# Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Common env for SFT benchmark runs.

if [ -z "${SFT_ROOT:-}" ]; then
    SFT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
fi
export SFT_ROOT

unset PYTORCH_ALLOC_CONF
export OPTIM_TORCH=0
export IXATTNBKD_DEBUG_FIND_FA_BWD_IMP_MODE=1
export PYTHONUNBUFFERED=1
