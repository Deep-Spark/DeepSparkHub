# Llama2-13B (Megatron-LM)

## Model Description

Llama 2 is a large language model released by Meta in 2023, with parameters ranging from 7B to 70B. Compared to LLaMA,
the training corpus of Llama 2 is 40% longer, and the context length has been upgraded from 2048 to 4096, allowing for
understanding and generating longer texts. This directory provides a Megatron-based pretraining benchmark recipe for
the 13B variant.

The model definition keeps the full Llama2-13B shape: 40 layers, hidden size 5120, FFN size 13824, and multi-head
attention with 40 heads (no GQA).

- L0: 5 steps with mock data.
- L1: 100 steps by default with the RedPajama text dataset.

These are benchmark recipes, not complete model-pretraining runs.

## Supported Environments

| GPU     | [IXUCA SDK](https://gitee.com/deep-spark/deepspark#%E5%A4%A9%E6%95%B0%E6%99%BA%E7%AE%97%E8%BD%AF%E4%BB%B6%E6%A0%88-ixuca) | Release  |
| :-----: | :-----: | :-----: |
| BI-V150 | 5.0.0 | 26.12 |

## Model Preparation

### Prepare Resources

Prepare a local Llama2 tokenizer directory. For L1 with real data, also prepare the RedPajama text document dataset.

```bash
export TOKENIZER_PATH=/path/to/llama2-tokenizer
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
cd models/nlp/llm/llama2-13b/megatron-lm
./scripts/pretrain_llama2_13b_l0.sh
```

Run the L1 benchmark:

```bash
cd models/nlp/llm/llama2-13b/megatron-lm
./scripts/pretrain_llama2_13b_l1.sh
```

The default L1 configuration uses 8 GPUs, TP=4, PP=1, sequence length 4096, global batch size 16, and bf16.

Runtime metadata and parsed metrics are written under the selected log directory.

## References

- [Llama-2-13b-hf](https://huggingface.co/meta-llama/Llama-2-13b-hf)
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
- [Qwen3-32B Megatron-LM benchmark](../../qwen3-32b/megatron-lm) (reference recipe in this repository)
