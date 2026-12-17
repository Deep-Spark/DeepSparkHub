# DeepSeek-V3 (Megatron-LM)

## Model Description

DeepSeek-V3 is a large mixture-of-experts decoder-only language model with Multi-head Latent Attention (MLA). The full model has 671B total parameters and 37B active parameters per token, with 61 layers, 256 routed experts and top-8 routing. This directory provides a Megatron-based pretraining benchmark recipe.

A single 16-GPU node cannot hold the full model. The benchmark scales the shape down to 16 layers, hidden size 2048 and 64 experts while preserving MLA and MoE routing. TP=2 and EP=8 are used across 16 GPUs.

- L0: 3 steps with mock data.
- L1: 30 steps by default with the RedPajama text dataset.

These are benchmark recipes, not complete model-pretraining runs.

## Supported Environments

| GPU     | [IXUCA SDK](https://gitee.com/deep-spark/deepspark#%E5%A4%A9%E6%95%B0%E6%99%BA%E7%AE%97%E8%BD%AF%E4%BB%B6%E6%A0%88-ixuca) | Release  |
| :-----: | :-----: | :-----: |
| BI-V150 | 5.0.0 | 26.12 |

## Model Preparation

### Prepare Resources

Prepare a local DeepSeek-V3 tokenizer directory. For L1 with real data, also prepare the RedPajama text document dataset.

```bash
export TOKENIZER_PATH=/path/to/deepseek-v3-tokenizer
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
cd models/nlp/llm/deepseek-v3/megatron-lm
./scripts/pretrain_deepseek_v3_l0.sh
```

Run the L1 benchmark:

```bash
cd models/nlp/llm/deepseek-v3/megatron-lm
./scripts/pretrain_deepseek_v3_l1.sh
```

The default L1 configuration uses 16 GPUs, TP=2, EP=8, sequence length 2048, global batch size 16 and bf16. Multi-token prediction is disabled, matching the source shell case.

Runtime metadata and parsed metrics are written under the selected log directory.

## Model Results

Public validation results are pending. Fill this table only with results reproduced in the declared IXUCA SDK/container environment.

| Job | GPUs | Layers | Experts | Precision | Steps | Sequence | Global batch | Iteration time | Throughput | Final loss | Max memory |
| :-- | ---: | -----: | ------: | :-------- | ----: | -------: | -----------: | :------------- | :--------- | ---------: | ---------: |
| L0  | 16   | 16     | 64      | bf16      | 3     | 2048     | 16           | -              | -          | -          | -          |
| L1  | 16   | 16     | 64      | bf16      | 30    | 2048     | 16           | -              | -          | -          | -          |

## Known Limitations

- The benchmark uses a scaled-down shape (16 layers, H2048, 64 experts), not the full 671B model.
- Multi-token prediction is disabled to match the source case.
- `llm_train_bench` and the IX-Megatron stack must be provided by the validation environment; pin their public releases before final publication.
- This recipe has not been validated in the public DeepSparkHub CI environment yet.

## References

- [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3)
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
