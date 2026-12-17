#!/bin/bash
# Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

grep -rho "lm loss: [0-9.E+-]\+" $1 | sed 's/lm loss: //'
