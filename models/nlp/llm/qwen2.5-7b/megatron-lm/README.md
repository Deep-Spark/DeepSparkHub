# Qwen2.5-7B (Megatron-LM)

## Model Description

Qwen2.5 is an advanced large language model series developed by Alibaba Cloud, offering significant improvements over
its predecessor. With enhanced capabilities in coding, mathematics, and structured data processing, it supports context
lengths up to 128K tokens and generates outputs up to 8K tokens. This directory provides a Megatron-based pretraining
benchmark recipe for the 7B dense variant.

The model definition keeps the full Qwen2.5-7B shape: 28 layers, hidden size 3584, FFN size 18944, GQA with 28 query
heads and 4 key/value groups, and QKV bias.

- L0: 5 steps with mock data.
- L1: 100 steps by default with the RedPajama text dataset.

These are benchmark recipes, not complete model-pretraining runs.

## Supported Environments

| GPU     | [IXUCA SDK](https://gitee.com/deep-spark/deepspark#%E5%A4%A9%E6%95%B0%E6%99%BA%E7%AE%97%E8%BD%AF%E4%BB%B6%E6%A0%88-ixuca) | Release  |
| :-----: | :-----: | :-----: |
| BI-V150 | 5.0.0 | 26.12 |

## Model Preparation

### Prepare Resources

Prepare a local Qwen2.5 tokenizer directory. For L1 with real data, also prepare the RedPajama text document dataset.

```bash
export TOKENIZER_PATH=/path/to/qwen2.5-tokenizer
export DATASET=/path/to/RedPajama_text_document
```

Do not commit model weights, tokenizers, datasets, logs, or training outputs.

### Install Dependencies

Use the DeepSparkHub validation container when available. For a custom environment, install the Python requirements and
then install the approved ixmegatron/llm_train_bench builds according to their release instructions.

```bash
python3 -m pip install -r requirements.txt
```

## Model Training

Run the L0 smoke benchmark:

```bash
cd models/nlp/llm/qwen2.5-7b/megatron-lm
./scripts/pretrain_qwen2_5_7b_l0.sh
```

Run the L1 benchmark:

```bash
cd models/nlp/llm/qwen2.5-7b/megatron-lm
./scripts/pretrain_qwen2_5_7b_l1.sh
```

The default L1 configuration uses 8 GPUs, TP=4, PP=1, sequence length 4096, global batch size 16, and bf16.

Runtime metadata and parsed metrics are written under the selected log directory.

## References

- [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B)
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
- [Qwen3-32B Megatron-LM benchmark](../../qwen3-32b/megatron-lm) (reference recipe in this repository)
