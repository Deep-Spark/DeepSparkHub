# DeepSeek-V4-Flash (Megatron-Bridge)

## Model Description

DeepSeek-V4-Flash is a large mixture-of-experts decoder-only language model. This directory provides a Megatron-Bridge PEFT (LoRA/DoRA) SFT benchmark recipe for the first 4 layers of DeepSeek-V4-Flash-0731.

The benchmark uses the `DeepSeek-V4-Flash-0731-4L` weights (the HF checkpoint trimmed to 4 layers) and a locally registered `deepseek_v4_flash_no_mtp_peft_config` recipe. `dsv4_mbridge_adapt.py` and `sitecustomize.py` install the model-specific adapter into torchrun workers without changing the installed `megatron-bridge` package.

- The default recipe runs 30 steps with TP=1, PP=1, EP=16 on 16 GPUs.
- Data is local SQuAD parquet with `schema_adapter=squad`; sequences are unpacked.

This is a benchmark recipe, not a complete model-finetuning run.

## Supported Environments

| GPU     | [IXUCA SDK](https://gitee.com/deep-spark/deepspark#%E5%A4%A9%E6%95%B0%E6%99%BA%E7%AE%97%E8%BD%AF%E4%BB%B6%E6%A0%88-ixuca) | Release  |
| :-----: | :-----: | :-----: |
| BI-V150 | 5.0.0 | 26.12 |

## Model Preparation

### Prepare Resources

Prepare the 4-layer DeepSeek-V4-Flash-0731 HF weights and a local SQuAD parquet directory containing `train.parquet`.

```bash
export MODEL_PATH=/path/to/DeepSeek-V4-Flash-0731-4L
export DATASET_DIR=/path/to/squad
```

`MODEL_WEIGHTS_DIR` plus `WEIGHT_NAME` can be used instead of `MODEL_PATH`. Do not commit model weights, datasets, logs, or training outputs.

### Install Dependencies

Use the DeepSparkHub validation container when available. The environment must provide `ixmegatron`, `megatron-bridge`, and `llm_train_bench`.

```bash
python3 -m pip install -r requirements.txt
```

## Model Training

Run the LoRA PEFT benchmark:

```bash
cd models/nlp/llm/deepseek-v4-flash/megatron-bridge
./run_lora_sft.sh
```

Useful overrides include:

```bash
export MODE=dora
export TRAIN_STEPS=30
export GPUS_PER_NODE=16
export MODEL_TAG=deepseek_v4_flash_4l_mbridge_dora
./run_lora_sft.sh
```

Runtime metadata, parsed metrics and loss curves are written under the selected log directory.

## Model Results

Public validation results are pending. Fill this table only with results reproduced in the declared IXUCA SDK/container environment.

| Recipe | GPUs | TP | PP | EP | Steps | Sequence | Iteration time | Throughput | Final loss | Max memory |
| :----- | ---: | -: | -: | -: | ----: | -------: | :------------- | :--------- | ---------: | ---------: |
| LoRA   | 16   | 1  | 1  | 16 | 30    | 4096     | -              | -          | -          | -          |

## Known Limitations

- The benchmark uses a 4-layer trim of DeepSeek-V4-Flash-0731, not the full model.
- The local adapter falls back to `alltoall` dispatch when HybridEP is unavailable and clones MLA KV-LayerNorm outputs for the fused RoPE path.
- `llm_train_bench` and the IX-Megatron/Megatron-Bridge stack must be provided by the validation environment; pin their public releases before final publication.
- This recipe has not been validated in the public DeepSparkHub CI environment yet.

## References

- [DeepSeek-V3 (DeepSeek-V4 family)](https://huggingface.co/deepseek-ai)
- [Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge)
