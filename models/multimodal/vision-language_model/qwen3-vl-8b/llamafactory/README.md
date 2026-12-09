# Qwen3-VL-8B (LLaMA-Factory)

## Model Description

Qwen3-VL-8B-Instruct is a vision-language model for image, video, and text understanding. This directory provides self-contained full SFT and LoRA SFT benchmark recipes based on LLaMA-Factory, Transformers, and DeepSpeed.

The default recipes run 30 optimization steps on at most 1,000 samples. They are intended for functional and performance validation, not as complete model-finetuning recipes.

## Supported Environments

| GPU     | [IXUCA SDK](https://gitee.com/deep-spark/deepspark#%E5%A4%A9%E6%95%B0%E6%99%BA%E7%AE%97%E8%BD%AF%E4%BB%B6%E6%A0%88-ixuca) | Release  |
| :-----: | :-----: | :-----: |
| BI-V150 | To be validated in the target container | dev-only |

## Model Preparation

### Prepare Resources

Download the Qwen3-VL-8B-Instruct weights and prepare a LLaMA-Factory multimodal dataset directory. The dataset directory must contain `dataset_info.json` and define the text, image, and video datasets referenced by `configs/full.yaml` and `configs/lora.yaml`.

```bash
export MODEL_PATH=/path/to/Qwen3-VL-8B-Instruct
export DATASET_DIR=/path/to/llama-factory-multimodal-datasets
```

Do not commit model weights, processors, tokenizers, datasets, logs, or training outputs.

### Install Dependencies

Use the DeepSparkHub validation container when available, or install the Python requirements in an isolated environment:

```bash
python3 -m pip install -r requirements.txt
```

## Model Training

Run full SFT with 8 GPUs by default:

```bash
cd models/multimodal/vision-language_model/qwen3-vl-8b/llamafactory
./run_full_sft.sh
```

Run LoRA SFT with 4 GPUs by default:

```bash
cd models/multimodal/vision-language_model/qwen3-vl-8b/llamafactory
./run_lora_sft.sh
```

Useful overrides include:

```bash
export GPUS_PER_NODE=8
export TRAIN_STEPS=30
export MODEL_TAG=qwen3_vl_8b_full_validation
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

- The default `max_steps=30` and `max_samples=1000` settings are benchmark settings.
- Full SFT uses DeepSpeed ZeRO-3 and expects sufficient host memory.
- Exact behavior depends on the LLaMA-Factory, Transformers, DeepSpeed, and IXUCA SDK builds used for validation.
- The scripts require a Linux-like runtime with `torchrun`, `llamafactory-cli`, and `ixsmi`.

## References

- [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
- [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)
- [DeepSpeed](https://github.com/microsoft/DeepSpeed)
