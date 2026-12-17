# GLM-4.7 (LLaMA-Factory)

## Model Description

GLM-4.7 is a decoder-only large language model from the GLM family. This directory provides self-contained full SFT and LoRA SFT benchmark recipes based on LLaMA-Factory, Transformers, and DeepSpeed for the first 2 layers of GLM-4.7-Flash.

The benchmark uses the `GLM-4.7-Flash-2L` weights, `template: glm4_7`, FlashAttention-2, and runs 30 optimization steps on at most 1,000 samples. Full SFT uses DeepSpeed ZeRO-3 with CPU offload, while LoRA SFT uses ZeRO-2 with CPU offload. These recipes are intended for functional and performance validation, not as complete model-finetuning runs.

## Supported Environments

| GPU     | [IXUCA SDK](https://gitee.com/deep-spark/deepspark#%E5%A4%A9%E6%95%B0%E6%99%BA%E7%AE%97%E8%BD%AF%E4%BB%B6%E6%A0%88-ixuca) | Release  |
| :-----: | :-----: | :-----: |
| BI-V150 | 5.0.0 | 26.12 |

## Model Preparation

### Prepare Resources

Prepare the 2-layer GLM-4.7-Flash weights and a LLaMA-Factory dataset directory. The dataset directory must contain `dataset_info.json` and define the datasets referenced by `configs/full.yaml` and `configs/lora.yaml`.

```bash
export MODEL_PATH=/path/to/GLM-4.7-Flash-2L
export DATASET_DIR=/path/to/llama-factory-datasets
```

`MODEL_WEIGHTS_DIR` plus `WEIGHT_NAME` can be used instead of `MODEL_PATH`. Do not commit model weights, tokenizers, datasets, logs, or training outputs.

### Install Dependencies

Use the DeepSparkHub validation container when available, or install the Python requirements in an isolated environment:

```bash
python3 -m pip install -r requirements.txt
```

## Model Training

Run full SFT with 4 GPUs by default:

```bash
cd models/nlp/llm/glm-4.7/llamafactory
./run_full_sft.sh
```

Run LoRA SFT with 4 GPUs by default:

```bash
cd models/nlp/llm/glm-4.7/llamafactory
./run_lora_sft.sh
```

Useful overrides include:

```bash
export GPUS_PER_NODE=4
export TRAIN_STEPS=30
export MODEL_TAG=glm47_2l_full_validation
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

- The benchmark uses a 2-layer trim of GLM-4.7-Flash, not the full model.
- The default `max_steps=30` and `max_samples=1000` settings are benchmark settings.
- Exact behavior depends on the LLaMA-Factory, Transformers, DeepSpeed, FlashAttention, and IXUCA SDK builds used for validation.
- The scripts require a Linux-like runtime with `torchrun`, `llamafactory-cli`, and `ixsmi`.

## References

- [GLM-4](https://huggingface.co/THUDM/glm-4-9b)
- [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)
- [DeepSpeed](https://github.com/microsoft/DeepSpeed)
