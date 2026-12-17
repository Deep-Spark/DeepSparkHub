#!/bin/bash
# Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Common env. Training entry comes from ixmegatron.megatron_launcher.

if [ -z "${PRETRAIN_ROOT:-}" ]; then
    PRETRAIN_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
fi
export PRETRAIN_ROOT

WORKDIR="${PRETRAIN_ROOT}/.workdir"
mkdir -p "${WORKDIR}"
export WORKDIR

if ! python3 -c 'import megatron.core' >/dev/null 2>&1; then
    echo "错误：未找到 Megatron-LM。请检查它是否已安装在当前环境中。" >&2
    exit 1
fi
if ! python3 -c 'import ixmegatron.megatron_launcher' >/dev/null 2>&1; then
    echo "错误：未找到 ixmegatron.megatron_launcher。" >&2
    exit 1
fi

export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_NET_SHARED_BUFFERS=0
export OMP_NUM_THREADS=4
export NCCL_CUMEM_ENABLE=0
export UMD_KERNELARGSUPLOADMETHOD=1
export MEGATRON_RERUN_LOG=1
export NCCL_P2P_LEVEL=SYS
export NCCL_NET_DISABLE_INTRA=1
export PYTHONUNBUFFERED=1
