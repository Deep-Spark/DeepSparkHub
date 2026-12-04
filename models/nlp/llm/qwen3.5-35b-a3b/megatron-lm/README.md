# Qwen3.5-35B-A3B (Megatron-LM)

## Model Description

Qwen3.5-35B-A3B is a Mixture-of-Experts (MoE) large language model with 35B total parameters and approximately 3B activated parameters per token. This directory is reserved for its Megatron-LM training benchmark recipe on Iluvatar CoreX GPUs.

> **Status: recipe pending.** A fully validated, self-contained Megatron-LM configuration (model definition, parallelism plan, and data pipeline) has not been published here yet. This README documents the planned recipe so that the model slot and index entries are in place. Do not treat the settings below as validated results.

Planned recipe shape, following the other pretrain benchmarks in this repository:

- Model definition derived from the official Qwen3.5-35B-A3B architecture (MoE transformer, shared experts, fine-grained expert routing).
- `configs/` with a full model definition and a reduced-layer benchmark variant for smoke runs.
- `scripts/` with an L0 mock-data smoke run and an L1 benchmark run (data path and tokenizer supplied through explicit `DATASET` / `TOKENIZER_PATH` environment variables).
- `lib/` helpers shared with the other Megatron-LM benchmark recipes in this repository.

## Model Preparation

### Prepare Resources

Download the Qwen3.5-35B-A3B weights and tokenizer from the official model repository, and prepare a pretraining dataset (for example RedPajama) in a Megatron-LM compatible format.

```bash
export TOKENIZER_PATH=/path/to/Qwen3.5-35B-A3B-tokenizer
export DATASET=/path/to/pretrain-dataset
```

Do not commit model weights, tokenizers, datasets, logs, or training outputs.

### Install Dependencies

Use the DeepSparkHub validation container when available, or install Megatron-LM and its dependencies in an isolated environment. The exact dependency list will be published together with the runnable recipe.

## Model Training

No runnable entrypoint is published yet. Once the recipe lands, training will follow the same pattern as the other Megatron-LM benchmarks:

```bash
cd models/nlp/llm/qwen3.5-35b-a3b/megatron-lm
./scripts/pretrain_qwen3_35b_a3b_l0.sh   # smoke run, mock data
./scripts/pretrain_qwen3_35b_a3b_l1.sh   # benchmark run
```

## Model Results

No validation results are available yet.

| Recipe | GPUs | Steps | Samples | Iteration time | Throughput | Final loss | Max memory |
| :----- | ---: | ----: | ------: | :------------- | :--------- | ---------: | ---------: |
| Pretrain (planned) | - | - | - | - | - | - | - |

## Known Limitations

- This is a documentation-only placeholder; no Megatron-LM configuration or script in this directory has been validated.
- MoE training adds expert-parallelism and routing considerations that must be tuned on the target hardware; do not extrapolate settings from dense-model recipes such as Qwen3-32B.
- Release metadata is marked dev-only until a real run is reproduced in the target IXUCA SDK/container environment.

## References

- [Qwen3.5 model series](https://huggingface.co/Qwen)
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
- [Qwen3-32B Megatron-LM benchmark](../qwen3-32b/megatron-lm) (reference recipe in this repository)
