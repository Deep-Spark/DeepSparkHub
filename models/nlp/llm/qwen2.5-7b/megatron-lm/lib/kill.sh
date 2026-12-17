#!/bin/bash -x
# Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
ps aux | grep -E "pretrain_gpt|ixmegatron.megatron_launcher" | grep -v grep | awk '{print $2}' | xargs kill -9
ps aux | grep "ixsmi" | grep -v grep | awk '{print $2}' | xargs kill -9
