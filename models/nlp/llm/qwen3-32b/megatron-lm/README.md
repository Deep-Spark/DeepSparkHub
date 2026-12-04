# Qwen3-32B (Megatron-LM)

## Model Description

Qwen3-32B is a dense decoder-only large language model. This directory provides a Megatron-based pretraining benchmark recipe.

The full model definition contains 64 layers. The benchmark reduces the language model to 40 layers while preserving hidden size, FFN size, GQA, and sequence settings so that the recipe fits 16 x BI-V150 32GB GPUs.

- L0: 5 steps with mock data.
- L1: 100 steps by default with the RedPajama text dataset.

These are benchmark recipes, not complete model-pretraining runs.

## Supported Environments

| GPU     | [IXUCA SDK](https://gitee.com/deep-spark/deepspark#%E5%A4%A9%E6%95%B0%E6%99%BA%E7%AE%97%E8%BD%AF%E4%BB%B6%E6%A0%88-ixuca) | Release  |
| :-----: | :-----: | :-----: |
| BI-V150 | To be validated in the target container | dev-only |

## Model Preparation

### Prepare Resources

Prepare a local Qwen3 tokenizer directory. For L1 with real data, also prepare the RedPajama text document dataset.

```bash
export TOKENIZER_PATH=/path/to/qwen3-tokenizer
export DATASET=/path/to/RedPajama_text_document
```

Do not commit model weights, tokenizers, datasets, logs, or training outputs.

### Install Dependencies

Use the DeepSparkHub validation container when available. For a custom environment, install the Python requirements and then install the approved ixmegatron/llm_train_bench builds according to their release instructions.

```bash
python3 -m pip install -r requirements.txt
```

## Model Training

Run the L0 smoke benchmark:

```bash
cd models/nlp/llm/qwen3-32b/megatron-lm
./scripts/pretrain_qwen3_32b_l0.sh
```

Run the L1 benchmark:

```bash
cd models/nlp/llm/qwen3-32b/megatron-lm
./scripts/pretrain_qwen3_32b_l1.sh
```

The default L1 configuration uses 16 GPUs, TP=4, PP=4, sequence length 4096, global batch size 16, bf16, and full block recomputation.

Runtime metadata and parsed metrics are written under the selected log directory.

## Model Results

Public validation results are pending. Fill this table only with results reproduced in the declared IXUCA SDK/container environment.

| Job | GPUs | Layers | Precision | Steps | Sequence | Global batch | Iteration time | Throughput | Final loss | Max memory |
| :-- | ---: | -----: | :-------- | ----: | -------: | -----------: | :------------- | :--------- | ---------: | ---------: |
| L0  | 16   | 40     | bf16      | 5     | 4096     | 16           | -              | -          | -          | -          |
| L1  | 16   | 40     | bf16      | 100   | 4096     | 16           | -              | -          | -          | -          |

## Known Limitations

- The benchmark uses 40 of the full model's 64 layers.
- L1 uses the RedPajama document dataset path; the original internal comment incorrectly referred to C4 and has been corrected here.
- `llm_train_bench` and the IX-Megatron stack must be provided by the validation environment; pin their public releases before final publication.
- This recipe has not been validated in the public DeepSparkHub CI environment yet.

## References

- [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B)
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
