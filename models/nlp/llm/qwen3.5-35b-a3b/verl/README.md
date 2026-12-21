# Qwen3.5-35B-A3B GRPO (verl)

## Model Description

Qwen3.5-35B-A3B is a Mixture-of-Experts (MoE) large language model with 35B total parameters and approximately 3B activated parameters per token. This directory is reserved for its verl reinforcement-learning benchmark recipe (GRPO on GSM8K with FSDP and vLLM rollout) on Iluvatar CoreX GPUs.

> **Status: recipe pending.** A fully validated, self-contained verl configuration for this MoE model has not been published here yet. This README documents the planned recipe so that the model slot and index entries are in place. Do not treat the settings below as validated results.

Planned recipe shape, following the other verl GRPO benchmarks in this repository:

- A `run_qwen3_35b_a3b_gsm8k.sh` entrypoint derived from the [Qwen3-8B GRPO recipe](../qwen3-8b/verl), with model and dataset paths supplied through explicit `MODEL_PATH` / `DATASET_DIR` environment variables.
- Rollout with vLLM and actor/reference training with FSDP, adjusted for the MoE architecture (expert routing, larger activated-parameter memory footprint).
- The DeepSparkHub verl v0.5.0 patch set under `toolbox/verl/v0.5.0/patches`.

## Supported Environments

| GPU     | [IXUCA SDK](https://gitee.com/deep-spark/deepspark#%E5%A4%A9%E6%95%B0%E6%99%BA%E7%AE%97%E8%BD%AF%E4%BB%B6%E6%A0%88-ixuca) | Release  |
| :-----: | :-----: | :-----: |
| BI-V150 | 5.0.0 | 26.12 |

## Model Preparation

### Prepare Resources

Download the Qwen3.5-35B-A3B weights and tokenizer from the official model repository, and prepare the GSM8K parquet dataset (`gsm8k/train.parquet` and `gsm8k/test.parquet`).

```bash
export MODEL_PATH=/path/to/Qwen3.5-35B-A3B
export DATASET_DIR=/path/to/verl-datasets
```

Do not commit model weights, tokenizers, datasets, logs, or training outputs.

### Install Dependencies

Use the same verl v0.5.0 environment as the other verl recipes in this repository:

```bash
git clone https://github.com/volcengine/verl.git -b v0.5.0
cd verl
cp -rf <deepsparkhub-root>/toolbox/verl/v0.5.0/patches/* ./
pip3 install -r requirements.txt
python3 setup.py install
```

## Model Training

No runnable entrypoint is published yet. Once the recipe lands, training will follow the same pattern as the Qwen3-8B GRPO benchmark:

```bash
cd models/nlp/llm/qwen3.5-35b-a3b/verl
bash run_qwen3_35b_a3b_gsm8k.sh
```

## Model Results

No validation results are available yet.

| Recipe | GPUs | Dataset | Epochs | Reward | KL | Throughput | Max memory |
| :----- | ---: | :------ | -----: | -----: | -: | :--------- | ---------: |
| GRPO (planned) | - | GSM8K | - | - | - | - | - |

## Known Limitations

- This is a documentation-only placeholder; no verl configuration or script in this directory has been validated.
- MoE rollout and training add expert-routing and memory considerations that must be tuned on the target hardware; do not extrapolate settings from dense-model recipes such as Qwen3-8B.
- Public validation results are still pending.

## References

- [Qwen3.5 model series](https://huggingface.co/Qwen)
- [verl v0.5.0](https://github.com/volcengine/verl/tree/v0.5.0)
- [GSM8K](https://github.com/openai/grade-school-math)
- [Qwen3-8B verl GRPO recipe](../qwen3-8b/verl) (reference recipe in this repository)
