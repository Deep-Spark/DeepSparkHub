# Qwen3-8B GRPO (verl)

## Model Description

Qwen3 is the latest generation of large language models in the Qwen series, offering a comprehensive suite of dense and mixture-of-experts (MoE) models. Qwen3-8B is a dense decoder-only model with 8B parameters, supporting seamless switching between thinking mode (for complex logical reasoning, math, and coding) and non-thinking mode (for efficient, general-purpose dialogue), with strong multilingual support across 100+ languages.

This directory provides a GRPO reinforcement-learning benchmark recipe for GSM8K using verl, FSDP, and vLLM rollout on 16 GPUs. The recipe is intended for functional and performance validation; it is not a complete alignment-training pipeline.

## Supported Environments

| GPU     | [IXUCA SDK](https://gitee.com/deep-spark/deepspark#%E5%A4%A9%E6%95%B0%E6%99%BA%E7%AE%97%E8%BD%AF%E4%BB%B6%E6%A0%88-ixuca) | Release  |
| :-----: | :-----: | :-----: |
| BI-V150 | 5.0.0 | 26.12 |

## Model Preparation

### Prepare Resources

Download the Qwen3-8B weights and prepare the GSM8K parquet dataset. The dataset directory must contain `gsm8k/train.parquet` and `gsm8k/test.parquet`.

```bash
export MODEL_PATH=/path/to/Qwen3-8B
export DATASET_DIR=/path/to/verl-datasets
```

Do not commit model weights, tokenizers, datasets, logs, or training outputs.

### Install Dependencies

```bash
git clone https://github.com/volcengine/verl.git -b v0.5.0
cd verl
cp -rf <deepsparkhub-root>/toolbox/verl/v0.5.0/patches/* ./
pip3 install -r requirements.txt
python3 setup.py install
pip install qwen_vl_utils transformers==4.52.0
```

`<deepsparkhub-root>` is the local clone path of this repository; the patch set under `toolbox/verl/v0.5.0/patches` carries the Iluvatar CoreX adaptations for verl v0.5.0.

## Model Training

Run GRPO on GSM8K:

```bash
cd models/nlp/llm/qwen3-8b/verl
bash run_qwen3-8b_gsm8k.sh
```

Optional settings can be appended as verl/Hydra overrides:

```bash
bash run_qwen3-8b_gsm8k.sh trainer.total_epochs=1 trainer.test_freq=10
```

## Model Results

Public validation results are pending. Fill this table only with results reproduced in the declared IXUCA SDK/container environment.

| Recipe | GPUs | Dataset | Epochs | Reward | KL | Throughput | Max memory |
| :----- | ---: | :------ | -----: | -----: | -: | :--------- | ---------: |
| GRPO   | 16   | GSM8K   | 1      | -      | -  | -          | -          |

## Known Limitations

- The script targets verl v0.5.0 and depends on the DeepSparkHub patch set under `toolbox/verl/v0.5.0/patches`.
- FSDP parameter/optimizer offload and vLLM rollout require sufficient host memory and GPU memory.
- Public validation results are still pending.

## References

- [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)
- [verl v0.5.0](https://github.com/volcengine/verl/tree/v0.5.0)
- [GSM8K](https://github.com/openai/grade-school-math)
- [deepseek-llm-7b verl recipe](../deepseek-llm-7b/verl) (reference recipe in this repository)
