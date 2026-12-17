# Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Install the DeepSeek-V4 case adapter for Megatron-Bridge workers.

``case.sh`` puts this directory first on ``PYTHONPATH``. Python imports
``sitecustomize`` at startup, so the shared launcher scripts under
``llm_train_bench/mbridge`` stay as shipped.

Only torchrun workers that are about to run ``run_recipe.py`` or
``run_conversion.py`` install the adapter. Installation waits until
``init_ixmegatron()`` has read ``--replace-hadamard-transform``. Importing
Megatron Bridge earlier would initialize IxMegatron with default configs,
and a later init is a no-op. The torchrun parent and the benchmark's log
parser do not install the adapter.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import traceback


_ENTRY_SCRIPTS = {"run_recipe.py", "run_conversion.py"}


def _chain_next_sitecustomize() -> None:
    """Run a later sitecustomize, such as the system apport hook."""
    this_file = os.path.abspath(__file__)
    for entry in sys.path:
        if not entry:
            continue
        candidate = os.path.join(entry, "sitecustomize.py")
        if not os.path.isfile(candidate):
            continue
        if os.path.abspath(candidate) == this_file:
            continue
        spec = importlib.util.spec_from_file_location("_next_sitecustomize", candidate)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return


def _bridge_worker() -> bool:
    if "RANK" not in os.environ and "LOCAL_RANK" not in os.environ:
        return False
    return any(os.path.basename(arg) in _ENTRY_SCRIPTS for arg in sys.argv)


def _install_adapter() -> None:
    try:
        import dsv4_mbridge_adapt

        dsv4_mbridge_adapt.install()
    except Exception:
        traceback.print_exc()
        raise SystemExit(1) from None


def _defer_install_until_ixmegatron_init() -> None:
    """Run the adapter after IxMegatron has applied CLI-selected patches."""
    import ixmegatron.common as common
    import ixmegatron.common.initialize as initialize

    original = initialize.init_ixmegatron
    if getattr(original, "_dsv4_case_deferred", False):
        return

    def init_ixmegatron():
        original()
        _install_adapter()

    init_ixmegatron._dsv4_case_deferred = True
    initialize.init_ixmegatron = init_ixmegatron
    common.init_ixmegatron = init_ixmegatron


def _install() -> None:
    _chain_next_sitecustomize()
    if not _bridge_worker():
        return
    _defer_install_until_ixmegatron_init()


_install()
