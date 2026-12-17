# Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4 gaps filled for this case, outside the megatron-bridge tree.

Installed ``megatron.bridge`` has no DSv4 LoRA recipe, reads the Flash hub id
instead of ``DEEPSEEK_V4_FLASH_HF_PATH``, and turns HybridEP plus shared-expert
overlap on. This stack has no HybridEP package, and IxTE's row-parallel linear
plus fused MLA RoPE need the two runtime adjustments below.

``install()`` is called from this directory's ``sitecustomize.py``. ``case.sh``
puts the directory on ``PYTHONPATH``, so torchrun workers load it without
editing the shared Megatron-Bridge launcher scripts.
"""

from __future__ import annotations

import os

_INSTALLED = False

_LORA_TARGET_MODULES = (
    "linear_q_down_proj",
    "linear_q_up_proj",
    "linear_kv_proj",
    "linear_proj",
    "linear_fc1",
    "linear_fc2",
)


def install() -> None:
    """Register the case recipe and the DSv4 runtime adjustments."""
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    _patch_provider_bridge()
    _patch_flex_dispatcher()
    _register_peft_recipe()


def _hybridep_available() -> bool:
    try:
        from deep_ep import HybridEPBuffer  # noqa: F401
    except ImportError:
        return False
    return True


def _clone_kv_layernorm_output(model: list) -> list:
    """Give fused MLA RoPE a private KV-norm tensor on DeepSeek-V4 only.

    IxTE saves the RMSNorm output. ``fused_mla_rope_inplace`` then ``copy_``s
    into a view of that storage, and backward fails while unpacking
    ``saved_tensors``.
    """
    import torch

    patched: list[str] = []
    for root in model:
        for name, module in root.named_modules():
            if not type(module).__name__.startswith("DSv4Hybrid"):
                continue
            norm = getattr(module, "kv_layernorm", None)
            if norm is None or getattr(norm, "_dsv4_rope_output_cloned", False):
                continue
            original = norm.forward

            def forward(inp, *args, _original=original, **kwargs):
                out = _original(inp, *args, **kwargs)
                if isinstance(out, torch.Tensor):
                    return out.clone()
                if isinstance(out, tuple) and out and isinstance(out[0], torch.Tensor):
                    return (out[0].clone(), *out[1:])
                return out

            norm.forward = forward
            norm._dsv4_rope_output_cloned = True
            patched.append(f"{name}.kv_layernorm")
    if patched:
        from megatron.bridge.utils.common_utils import print_rank_0

        print_rank_0(
            "DeepSeek-V4 case adapter: cloned "
            f"{len(patched)} kv_layernorm outputs before fused MLA RoPE. "
            f"First: {patched[0]}"
        )
    return model


def _register_kv_clone(provider) -> None:
    hooks = getattr(provider, "_pre_wrap_hooks", None) or []
    if _clone_kv_layernorm_output not in hooks:
        provider.register_pre_wrap_hook(_clone_kv_layernorm_output)


def _patch_provider_bridge() -> None:
    from megatron.bridge.models.deepseek.deepseek_v4_bridge import DeepSeekV4Bridge

    if getattr(DeepSeekV4Bridge.provider_bridge, "_dsv4_case_wrapped", False):
        return
    original = DeepSeekV4Bridge.provider_bridge

    def provider_bridge(self, hf_pretrained, *args, **kwargs):
        provider = original(self, hf_pretrained, *args, **kwargs)
        if not _hybridep_available():
            provider.moe_token_dispatcher_type = "alltoall"
            provider.moe_flex_dispatcher_backend = None
            provider.moe_shared_expert_overlap = False
        _register_kv_clone(provider)
        return provider

    provider_bridge._dsv4_case_wrapped = True
    DeepSeekV4Bridge.provider_bridge = provider_bridge


def _fallback_to_alltoall(model_config) -> None:
    model_config.moe_token_dispatcher_type = "alltoall"
    model_config.moe_flex_dispatcher_backend = None
    model_config.moe_shared_expert_overlap = False


def _patch_flex_dispatcher() -> None:
    import megatron.bridge.training.flex_dispatcher_backend as flex

    if getattr(flex.apply_flex_dispatcher_backend, "_dsv4_case_wrapped", False):
        return
    original_apply = flex.apply_flex_dispatcher_backend
    original_validate = flex.validate_flex_dispatcher_backend

    def apply_flex_dispatcher_backend(model_config, moe_flex_dispatcher_backend=None):
        backend = moe_flex_dispatcher_backend or getattr(model_config, "moe_flex_dispatcher_backend", None)
        if backend == "hybridep" and not _hybridep_available():
            _fallback_to_alltoall(model_config)
            return None
        return original_apply(model_config, moe_flex_dispatcher_backend)

    def validate_flex_dispatcher_backend(model_config):
        backend = getattr(model_config, "moe_flex_dispatcher_backend", None)
        dispatcher = getattr(model_config, "moe_token_dispatcher_type", None)
        if dispatcher == "flex" and backend == "hybridep" and not _hybridep_available():
            _fallback_to_alltoall(model_config)
            return None
        return original_validate(model_config)

    apply_flex_dispatcher_backend._dsv4_case_wrapped = True
    flex.apply_flex_dispatcher_backend = apply_flex_dispatcher_backend
    flex.validate_flex_dispatcher_backend = validate_flex_dispatcher_backend
    # config.py binds the validator at import, and the launcher imports it
    # before this adapter runs.
    import sys

    config_mod = sys.modules.get("megatron.bridge.training.config")
    if config_mod is not None:
        config_mod.validate_flex_dispatcher_backend = validate_flex_dispatcher_backend


def deepseek_v4_flash_no_mtp_peft_config(peft_scheme: str = "lora"):
    """LoRA/DoRA on the upstream no-MTP SFT recipe.

    ``install()`` attaches this function to ``megatron.bridge.recipes``, so
    ``run_recipe.py --recipe`` uses the case definition whether or not the
    installed package already exports the same name.
    """
    import megatron.bridge.recipes.deepseek.h100.deepseek_v4 as recipe_mod
    from megatron.bridge.recipes.utils.dataset_utils import default_peft_config

    hf_path = os.environ.get("DEEPSEEK_V4_FLASH_HF_PATH")
    if hf_path:
        recipe_mod.DEEPSEEK_V4_FLASH_HF_PATH = hf_path

    cfg = recipe_mod.deepseek_v4_flash_no_mtp_sft_32gpu_h100_bf16_config()
    peft_cfg = default_peft_config(peft_scheme)
    if isinstance(peft_scheme, str) and peft_scheme.lower() in ("lora", "dora"):
        peft_cfg.dim = 16
        peft_cfg.alpha = 32
        peft_cfg.dropout = 0.0
        peft_cfg.target_modules = list(_LORA_TARGET_MODULES)
    cfg.peft = peft_cfg
    cfg.checkpoint.finetune = True
    cfg.checkpoint.load_optim = False
    return cfg


def _register_peft_recipe() -> None:
    import importlib

    import megatron.bridge.recipes as recipes

    recipes.deepseek_v4_flash_no_mtp_peft_config = deepseek_v4_flash_no_mtp_peft_config
    try:
        public = importlib.import_module("megatron.bridge.recipes.deepseek.deepseek_v4")
    except ModuleNotFoundError:
        return
    public.deepseek_v4_flash_no_mtp_peft_config = deepseek_v4_flash_no_mtp_peft_config
