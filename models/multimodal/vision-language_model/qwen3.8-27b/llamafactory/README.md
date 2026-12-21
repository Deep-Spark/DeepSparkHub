# Qwen3.8-27B (LLaMA-Factory)

## Model Description

Qwen3.8-27B is a 27B dense vision-language model. This directory provides self-contained full SFT and LoRA SFT benchmark recipes based on LLaMA-Factory, Transformers, and DeepSpeed.

Full SFT freezes the vision tower and multimodal projector, trains the language model with `template: qwen3_5_nothink`, an 8192-token cutoff, and DeepSpeed ZeRO-3 optimizer offload. LoRA SFT uses `template: qwen3_5`, a 3072-token cutoff, and ZeRO-3. Both recipes run 30 optimization steps on at most 1,000 samples across 16 GPUs.

These recipes are intended for functional and performance validation, not as complete model-finetuning runs.

## Supported Environments

| GPU     | [IXUCA SDK](https://gitee.com/deep-spark/deepspark#%E5%A4%A9%E6%95%B0%E6%99%BA%E7%AE%97%E8%BD%AF%E4%BB%B6%E6%A0%88-ixuca) | Release  |
| :-----: | :-----: | :-----: |
| BI-V150 | 5.0.0 | 26.12 |

## Model Preparation

### Prepare Resources

Prepare the Qwen3.8-27B weights and a LLaMA-Factory dataset directory. The dataset directory must contain `dataset_info.json` and define the datasets referenced by `configs/full.yaml` and `configs/lora.yaml`.

```bash
export MODEL_PATH=/path/to/Qwen3.8-27B
export DATASET_DIR=/path/to/llama-factory-datasets
```

`MODEL_WEIGHTS_DIR` plus `WEIGHT_NAME` can be used instead of `MODEL_PATH`. Do not commit model weights, tokenizers, datasets, logs, or training outputs.

### Install Dependencies

Use the DeepSparkHub validation container when available, or install the Python requirements in an isolated environment:

```bash
python3 -m pip install -r requirements.txt
```

## Model Training

Run full SFT with 16 GPUs by default:

```bash
cd models/multimodal/vision-language_model/qwen3.8-27b/llamafactory
./run_full_sft.sh
```

Run LoRA SFT with 16 GPUs by default:

```bash
cd models/multimodal/vision-language_model/qwen3.8-27b/llamafactory
./run_lora_sft.sh
```

Useful overrides include:

```bash
export GPUS_PER_NODE=16
export TRAIN_STEPS=30
export MODEL_TAG=qwen38_27b_full_validation
./run_full_sft.sh
```

Runtime metadata and parsed metrics are written under the selected log directory. Training outputs are removed after parsing unless `KEEP_OUTPUT=1` is set.

## Model Results

Public validation results are pending. Fill this table only with results reproduced in the declared IXUCA SDK/container environment.

| Recipe | GPUs | Steps | Samples | Iteration time | Throughput | Final loss | Max memory |
| :----- | ---: | ----: | ------: | :------------- | :--------- | ---------: | ---------: |
| Full SFT | - | - | - | - | - | - | - |
| LoRA SFT | - | - | - | - | - | - | - |

## Known Limitations

- Full SFT freezes the vision tower and the multimodal projector.
- The default `max_steps=30` and `max_samples=1000` settings are benchmark settings.
- Exact behavior depends on the LLaMA-Factory, Transformers, DeepSpeed, and IXUCA SDK builds used for validation.
- The scripts require a Linux-like runtime with `llamafactory-cli` and `ixsmi`.

## References

- [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)
- [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)
- [DeepSpeed](https://github.com/microsoft/DeepSpeed)
