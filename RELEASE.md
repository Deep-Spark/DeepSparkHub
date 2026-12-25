<!-- markdownlint-disable first-line-h1 -->
<!-- markdownlint-disable html -->
<!-- markdownlint-disable no-duplicate-heading -->
# Releasing DeepSparkHub

## Release Versioning

本项目采用基于发布年月的版本号命名策略，格式为 YY.MM，发布节奏为按季度发布，一般在每年的 3/6/9/12 月发布正式版本，版本号对应为 YY.03/YY.06/YY.09/YY.12。已发布版本与 IXUCA SDK 关联关系如下表所示：

| Release Date | Release Version | IXUCA SDK |
|--------------|-----------------|-----------|
| Dec 2026     | 26.12           | v5.0.0    |
| Sep 2026     | 26.09           | v5.0.0    |
| Jun 2026     | 26.06           | v4.4.0    |
| Mar 2026     | 26.03           | v4.4.0    |
| Dec 2025     | 25.12           | v4.3.0    |
| Sep 2025     | 25.09           | v4.3.0    |
| Jun 2025     | 25.06           | v4.2.0    |
| Mar 2025     | 25.03           | v4.2.0    |
| Dec 2024     | 24.12           | v4.1.1    |
| Sep 2024     | 24.09           | v4.1.1    |
| Jun 2024     | 24.06           | v3.4.0    |
| Mar 2024     | 24.03           | v3.1.1    |
| Dec 2023     | 23.12           | v3.1.0    |
| Sep 2023     | 23.09           | v3.1.0    |
| Jun 2023     | 23.06           | v3.0.0    |
| Mar 2023     | 23.03           | v3.0.0    |
| Dec 2022     | 22.12           | v2.3.0    |

## Release Notes

### DeepSparkHub 26.12

#### 模型与算法

* 新增了 16 个大模型预训练、微调及强化学习示例，基于 [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)、[Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge)、[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) 和 [verl](https://github.com/volcengine/verl) 框架

<table>
    <tr align="left"><th colspan="3">LLM / Multimodal</th></tr>
    <tr>
        <td>Llama2-13B Pretrain (Megatron-LM)</td>
        <td>Qwen2.5-7B Pretrain (Megatron-LM)</td>
        <td>Qwen3-32B Pretrain (Megatron-LM)</td>
    </tr>
    <tr>
        <td>Qwen3.5-35B-A3B Pretrain (Megatron-LM)</td>
        <td>DeepSeek-V3-Base Pretrain (Megatron-LM)</td>
        <td>DeepSeek-V4-Flash SFT (Megatron-Bridge)</td>
    </tr>
    <tr>
        <td>Qwen3-8B-Base SFT (LLaMA-Factory)</td>
        <td>Qwen3-VL-8B-Instruct SFT (LLaMA-Factory)</td>
        <td>Qwen2.5-Omni-3B SFT (LLaMA-Factory)</td>
    </tr>
    <tr>
        <td>Qwen3.8-27B SFT (LLaMA-Factory)</td>
        <td>DeepSeek-V4-Flash SFT (LLaMA-Factory)</td>
        <td>ERNIE SFT (LLaMA-Factory)</td>
    </tr>
    <tr>
        <td>Hy3 SFT (LLaMA-Factory)</td>
        <td>GLM-4.7 SFT (LLaMA-Factory)</td>
        <td>Qwen3-8B GRPO (verl)</td>
    </tr>
    <tr>
        <td>Qwen3.5-35B-A3B GRPO (verl)</td>
        <td></td>
        <td></td>
    </tr>
</table>

#### 修复更新

* 更新了 Qwen3 系列模型的支持环境信息至 SDK 5.0.0 / Release 26.12
* 修复了 `huggingface_hub` 缺失 `cached_download` 接口时 `diffusers` 导入失败的问题
* 修复了 CI 初始化脚本安装 `numactl` 前未更新 `apt` 软件包列表的问题

#### 版本关联

DeepSparkHub 26.12 对应天数软件栈 5.0.0 版本。

#### 贡献者

感谢以下社区贡献者

Junhao.Zhang，yicuixi，majorli6，honglyua。

欢迎以任何形式为 DeepSparkHub 项目贡献。

### DeepSparkHub 26.09

#### 模型与算法

* 新增了 6 个大模型训练微调示例，使用了 [ms-swift](https://github.com/modelscope/ms-swift) 工具箱
<table>
    </tr>
        <tr align="left"><th colspan=5>LLM</th></tr>
    <tr>
        <td>Qwen3-4B-Base Pretrain (ms-swift)</td>
        <td>Qwen3-4B-Instruct-2507 lora (ms-swift)</td>
        <td>Qwen3-4B-Instruct-2507 dpo (ms-swift)</td>
    </tr>
    <tr>
        <td>Qwen2.5-7B Pretrain (ms-swift)</td>
        <td>Qwen2.5-7B-Instruct lora (ms-swift)</td>
        <td>Qwen2.5-7B-Instruct dpo (ms-swift)</td>
    </tr>
</table>

#### 修复更新

* 修复了 BERT 预训练评估 dataloader 因打开文件过多导致的 "Too many open files" 报错问题
* 修复了 bind_pyt launcher 无法正确传递子进程退出码的问题
* 更新了 ResNet50 PaddlePaddle 分布式训练脚本，改用 --ips 参数指定分布式训练节点

#### 版本关联

DeepSparkHub 26.09 对应天数软件栈 5.0.0 版本。

#### 贡献者

感谢以下社区贡献者

yougouda，yicuixi，tianyu8057，majorli6，honglyua。

欢迎以任何形式为 DeepSparkHub 项目贡献。

### DeepSparkHub 26.06

#### 模型与算法

* 新增了 6 个大模型训练微调示例，使用了 [LoongForge](https://github.com/baidu-baige/LoongForge) 工具箱
<table>
    </tr>
        <tr align="left"><th colspan=5>LLM</th></tr>
    <tr>
        <td>Qwen3-0.6B SFT (LoongForge)</td>
        <td>Qwen3-4B SFT (LoongForge)</td>
        <td>Qwen3-8B SFT (LoongForge)</td>
    </tr>
    <tr>
        <td>Qwen3-0.6B Pretrain (LoongForge)</td>
        <td>Qwen3-4B Pretrain (LoongForge)</td>
        <td>Qwen3-8B Pretrain (LoongForge)</td>
    </tr>
</table>

#### 修复更新

* 修复了 ultralytics 版本对 yolov11 的兼容性问题

#### 版本关联

DeepSparkHub 26.06 对应天数软件栈 4.4.0 版本。

#### 贡献者

感谢以下社区贡献者

tao.jiang，majorli6，honglyua。

欢迎以任何形式为 DeepSparkHub 项目贡献。

### DeepSparkHub 26.03

#### 模型与算法

* 新增了 9 个大模型训练微调示例，使用了 [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) 工具箱

<table>
    </tr>
        <tr align="left"><th colspan=5>LLM</th></tr>
    <tr>
        <td>Qwen3-4B-Full-SFT (LLaMA-Factory)</td>
        <td>Qwen3-4B-DPO (LLaMA-Factory)</td>
        <td>Qwen3-4B-KTO (LLaMA-Factory)</td>
    </tr>
    <tr>
        <td>Qwen3-4B-LoRA-Pretrain (LLaMA-Factory)</td>
        <td>Qwen3-4B-LoRA-Reward (LLaMA-Factory)</td>
        <td>Qwen3-4B-LoRA-SFT (LLaMA-Factory)</td>
    </tr>
    <tr>
        <td>Qwen3-VL-4B-Full-SFT (LLaMA-Factory)</td>
        <td>Qwen3-VL-4B-LoRA-SFT (LLaMA-Factory)</td>
        <td>Qwen3-VL-4B-LoRA-DPO (LLaMA-Factory)</td>
    </tr>
</table>

#### 修复更新

* 修复了 numpy 版本对 Python 3.12 的兼容性问题
* 引入了 warmup 机制来平滑训练吞吐量
* 修复了 DeepSeekMoE 模型与 ColossalAI 0.4.8 版本的兼容性问题
* 更新了 DeepSeekMoE 模型名称（deepseek_moe_7b → deepseek-moe）
* 更新了 Qwen2.5-VL-7B 模型的分类目录（从 nlp/llm 移至 multimodal/vision-language_model）
* 优化了 YOLOv5 模型的 README 文档说明
* 删除了 YOLOv5-sample 冗余模型示例

#### 版本关联

DeepSparkHub 26.03 对应天数软件栈 4.4.0 版本。

#### 贡献者

感谢以下社区贡献者

shengyan.zhao，Zhiwen Fu，majorli6，honglyua。

欢迎以任何形式为 DeepSparkHub 项目贡献。

### DeepSparkHub 25.12

#### 模型与算法

* 新增了 8 个大模型训练微调示例，使用了 [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) 工具箱

<table>
    </tr>
        <tr align="left"><th colspan=5>LLM</th></tr>
    <tr>
        <td>Llama3-8B-DPO (LLaMA-Factory)</td>
        <td>Llama3-8B-Full-SFT (LLaMA-Factory)</td>
        <td>Llama3-8B-KTO (LLaMA-Factory)</td>
    </tr>
    <tr>
        <td>LlaMA3-8B-LoRA-Pretrain (LLaMA-Factory)</td>
        <td>Llama3-8B-LoRA-Reward (LLaMA-Factory)</td>
        <td>Llama3-8B-LoRA-SFT (LLaMA-Factory)</td>
    </tr>
    <tr>
        <td>Qwen2.5-VL-LoRA-DPO (LLaMA-Factory)</td>
        <td>Qwen2.5-VL-LoRA-SFT (LLaMA-Factory)</td>
        <td></td>
    </tr>
</table>

#### 修复更新

* 更新了 Stable Diffusion 2.1 模型的初始化脚本
* 更新了 KAN PyTorch 模型的 README 指导文档
* 优化了模型存放的路径，统一放到 models 子目录下 (#ID02NU)
* 修复了 UNet3D PyTorch 模型权重加载报错的问题

#### 版本关联

DeepSparkHub 25.12 对应天数软件栈 4.3.0 版本。

#### 贡献者

感谢以下社区贡献者

sanghui_ilu，李一力，fanglaipeng，majorli6，honglyua。

欢迎以任何形式为 DeepSparkHub 项目贡献。

### DeepSparkHub 25.09

#### 模型与算法

* 新增了 10 个大模型训练微调示例，其中 7 个为强化学习相关示例，使用了 [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) 和 [verl](https://github.com/volcengine/verl) 工具箱

<table>
    </tr>
        <tr align="left"><th colspan=5>大模型</th></tr>
    <tr>
        <td>Qwen2-7B GRPO (verl)</td>
        <td>Qwen2.5-VL-7B GRPO (verl)</td>
        <td>Qwen3-8B GRPO (verl)</td>
    </tr>
    <tr>
        <td>DeepSeek-LLM-7B PPO (verl)</td>
        <td>Gemma-2-2B-IT PPO (verl)</td>
        <td></td>
    </tr>
    <tr>
        <td>Llama-3-8B SFT (OpenRLHF)</td>
        <td>Mixtral-8x7B-v0.1 SFT (OpenRLHF)</td>
        <td></td>
    </tr>
    <tr>
        <td>CosyVoice2-0.5B (DeepSpeed)</td>
        <td>Llama-3-8B (Megatron-LM)</td>
        <td>Qwen2.5-3B (Colossal-AI)</td>
    </tr>
</table>

#### 修复更新

* 修复了 BERT TensorFlow 模型在 TensorFlow 升级后不支持 estimator 的问题（#ICWA6Y）
* 修复了 ResNet50 TensorFlow 模型在 TensorFlow 升级后，不兼容 normalization_layers 的问题（#ICWA59）
* 修复了 ResNet50 Pytorch 模型使用 DALI 情况下的 steps 数异常问题 (#ICV31B)
* 更新了 AlexNet、GoogLeNet 等模型所支持的最高 SDK 版本
* 同步了 Colossal-AI、Deepspeed 和 Megatron-Deepspeed 框架的最新代码

#### 版本关联

DeepSparkHub 25.09 版本中使用 verl 的模型对应 IXUCA SDK dev-only 版本，其余模型对应 SDK 4.3.0。

#### 贡献者

感谢以下社区贡献者

sanghui_ilu，李一力，郝燕龙，胡方健，lsy789，张汉涛，fanglaipeng，majorli6，honglyua。

欢迎以任何形式为 DeepSparkHub 项目贡献。

### DeepSparkHub 25.06

#### 模型与算法

* 新增了 1 个 PyTorch 训练小模型示例
* 新增了 5 个大模型强化学习微调示例，使用了 [verl](https://github.com/volcengine/verl) 和 [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) 工具箱

<table>
    <tr align="left"><th colspan=5>PyTorch</th></tr>
    <tr>
        <td>YOLOv11</td>
        <td></td>
    </tr>
        <tr align="left"><th colspan=5>大模型</th></tr>
    <tr>
        <td>Llama3-8B PPO (OpenRLHF)</td>
        <td>Llama3-8B DPO (OpenRLHF)</td>
        <td>Llama3-8B KTO (OpenRLHF)</td>
    </tr>
    <tr>
        <td>Qwen2.5-1.5B (verl)</td>
        <td>Qwen2.5-7B (verl)</td>
        <td></td>
    </tr>
</table>

#### 修复更新

* 优化了 AlphaPose 模型的冗余代码。
* 同步了 BERT，SSD 和 Bloom-7B1 等模型的最新代码。
* 更新了 Yi-1.5-6B 和 Yi-6B 模型的文本链接。
* 增加了 DeepSparkHub 全部模型的 json 配置文件。
* 增加了模型库首页的英文版 README 文档。

#### 版本关联

DeepSparkHub 25.06 对应天数软件栈 4.2.0 版本。

#### 贡献者

感谢以下社区贡献者

李一力，张文风，majorli6，honglyua，吴永乐。

欢迎以任何形式为 DeepSparkHub 项目贡献。

### DeepSparkHub 25.03

#### 模型与算法

* 新增了 9 个大模型训练示例，涉及 DeepSpeed，MoE-LLaVA 和 LLaMA-Factory 工具箱

<table>
    </tr>
        <tr align="left"><th colspan=5>大模型</th></tr>
    <tr>
        <td>GLM-4</td>
        <td>MiniCPM(DeepSpeed)</td>
        <td>Phi-3</td>
    </tr>
    <tr>
        <td>MoE-LLaVA-Phi2-2.7B</td>
        <td>MoE-LLaVA-Qwen-1.8B</td>
        <td>MoE-LLaVA-StableLM-1.6B</td>
    </tr>
    <tr>
        <td>Yi-6B (DeepSpeed)</td>
        <td>Yi-1.5-6B (DeepSpeed)</td>
        <td>Yi-VL-6B (LLaMA-Factory)</td>
    </tr>
</table>

#### 问题修复

* 同步了 Tacotron2 PyTorch 模型的最新代码。
* 删除了 ConvNeXt，Co-DETR 和 CenterNet 等模型的冗余代码，并对齐社区版本。
* 更新了 MMDetection 工具箱版本至 v3.3.0，并同步 ATSS、Cascade R-CNN、CornerNet 等模型代码。
* 增加了 cv/classification 和 cv/detection 的自动化 CI 脚本。
* 更新了所有模型 README 文档格式，补充了模型所支持的 IXUCA SDK 版本。

#### 版本关联

DeepSparkHub 25.03 对应天数软件栈 4.2.0 版本。

#### 贡献者

感谢以下社区贡献者

李一力，sanghui-ilu，majorli6，honglyua，吴永乐。

欢迎以任何形式为 DeepSparkHub 项目贡献。

### DeepSparkHub 24.12

#### 模型与算法

* 新增了 4 个 PyTorch 训练模型，其中 2 个为 Multimodal 模型
* 新增了 5 个大模型训练示例，涉及 ColossalAI，Megatron-LM 和 LLaMA-Factory

<table>
    <tr align="left"><th colspan=5>PyTorch</th></tr>
    <tr>
        <td>KAN</td>
        <td>Mamba-YOLO</td>
        <td>LLaVA 1.5</td>
    </tr>
    <tr>
        <td>Stable Diffusion 3</td>
        <td></td>
    </tr>
        <tr align="left"><th colspan=5>大模型</th></tr>
    <tr>
        <td>DeepSeek MoE 7B (ColossalAI)</td>
        <td>Llama3-8B SFT (ColossalAI)</td>
        <td>Mamba-2 (Megatron-LM)</td>
    </tr>
    <tr>
        <td>Mixtral 8x7B (Megatron-LM)</td>
        <td>Qwen2.5-7B SFT (LLaMA-Factory)</td>
        <td></td>
    </tr>
</table>

#### 问题修复

* 更新了 Llama2-7B (Megatron-DeepSpeed) 模型的数据集链接。
* 同步了 DBNet、Fast R-CNN 和 GoogLeNet 等 PyTorch 模型的代码。
* 同步了 BERT Base、FaceNet 和 ResNet50 等 TensorFlow 模型的代码。
* 同步了 ClossalAI、Megatron-DeepSpeed 和 OpenPCDet 工具箱的代码。

#### 版本关联

DeepSparkHub 24.12 对应天数软件栈 4.1.1 版本。

#### 贡献者

感谢以下人员做出的贡献：

李一力，sanghui-ilu，majorli6，honglyua，吴永乐。

欢迎以任何形式为 DeepSparkHub 项目贡献。

---

### DeepSparkHub 24.09

#### 模型与算法

* 新增了 5 个 PyTorch 训练模型，其中 3 个为 Stable Diffusion 模型

<table>
    <tr align="left"><th colspan=5>PyTorch</th></tr>
    <tr>
        <td>Stable Diffusion 1.5</td>
        <td>Stable Diffusion 2.1</td>
        <td>Stable Diffusion XL</td>
    </tr>
    <tr>
        <td>CenterMask2</td>
        <td>YOLOv10</td>
        <td></td>
    </tr>
</table>

* 新增了 4 个大语言模型相关训练示例。
  * ChatGLM3-6B (DeepSpeed)
  * Llama3-8B (Megatron-DeepSpeed)
  * Qwen1.5-7B (Firefly)
  * Qwen1.5-14B (Firefly)

#### 问题修复

* 修复了 HardNet PyTorch 模型的 torchvision 导入报错的问题。
* 同步了 AlexNet，EfficientNet_B4 等 PyTorch 模型的代码。
* 同步了 AlexNet，FaceNet，InceptionV3，VGG16 等 TensorFlow 模型的代码。
* 同步了工具箱 Megatron-Deepspeed 大语言模型框架的代码。

#### 版本关联

DeepSparkHub 24.09 对应天数软件栈 4.1.1 版本。

#### 贡献者

感谢以下人员做出的贡献：

李一力，sanghui-ilu，majorli，Jino Yang，吴永乐。

欢迎以任何形式为 DeepSparkHub 项目贡献。

---

### DeepSparkHub 24.06

#### 模型与算法

* 新增了 7 个 PyTorch 训练模型和对 [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) 工具箱的支持

<table>
    <tr align="left"><th colspan=5>PyTorch</th></tr>
    <tr>
        <td>Part-A2-Anchor</td>
        <td>Part-A2-Free</td>
        <td>PointRCNN-IoU</td>
        <td>RT-DETR</td>
    </tr>
    <tr>
        <td>SECOND</td>
        <td>SECOND-IoU</td>
        <td>YOLOv9</td>
        <td></td>
    </tr>
</table>

* 新增了 8 个大语言模型相关训练示例。
  * Aquila2-34B (Megatron-DeepSpeed)
  * Baichuan2-7B SFT (DeepSpeed)
  * Bloom-7B1 SFT LoRA (Firefly)
  * ChatGLM2-6B SFT (DeepSpeed)
  * Llama2-7B RLHF (Megatron-DeepSpeed)
  * Llama2-13B (Megatron-DeepSpeed)
  * Llama2-34B (Megatron-DeepSpeed)
  * Qwen-7B SFT LoRA Ptuning-V2 (Firefly)

#### 问题修复

* 修复了 CenterNet PyTorch 模型的 DCNv2 版本不配套的问题。
* 修复了 BERT Pytorch 模型的 h5py 依赖库版本不对的问题。
* 修复了 YOLOv7 模型在 PyTorch 2.x 版本训练启动报错的问题。
* 同步了 YOLOv5，FaceNet，AlexNet，InceptionV3，VGG16 模型的代码。
* 完善了 BiSeNetV2，DeepLabV3，SSD，YOLOv5 模型的说明文档。

#### 版本关联

DeepSparkHub 24.06 对应天数软件栈 3.4.0 版本。

#### 贡献者

感谢以下人员做出的贡献：

majorli，Jino Yang，李一力，shengquan.nian，wenfeng.zhang，吴永乐，zhaojun0044，xiaomei.wang，gaiqin.bai，sanghui-ilu。

欢迎以任何形式为 DeepSparkHub 项目贡献。

---

### DeepSparkHub 24.03

#### 模型与算法

* 新增了 10 个算法模型。

<table>
    <tr align="left"><th colspan=6>PyTorch</th></tr>
    <tr>
        <td>BiSeNetV2</td>
        <td>BLIP</td>
        <td>CenterPoint</td>
        <td>PAConv</td>
        <td>PointRCNN</td>
    </tr>
    <tr align="left"><th colspan=6>PaddlePaddle</th></tr>
    <tr>
        <td>DBNet++</td>
        <td>PP-OCR-EAST</td>
        <td>PP-YOLOE+</td>
        <td>SAST</td>
        <td>YOLOv5</td>
    </tr>
</table>

* 新增了基于分布式训练框架的大语言模型训练示例。
  * Megatron-DeepSpeed Llama-2-7B SFT
  * DeepSpeed Llama-2-7B Reward Model Finetuning

#### 问题修复

* 修复了 DeepLabV3+ PaddlePaddle 模型依赖安装不全的问题。
* 修复了 MobileSeg 和 Attention U-Net 模型训练步骤路径错误问题。
* 修复了 GLM 模型安装与准备步骤中的路径导引有误的问题。
* 清除了 Swin Transformer 模型目录下的冗余 pycache 文件。
* 完善了 basicVSR++，basicVSR，RealBasicVSR，TTVSR 模型的执行代码示例。

#### 版本关联

DeepSparkHub 24.03 对应天数软件栈 3.1.1 版本。

#### 贡献者

感谢以下人员做出的贡献：

majorli，songjian，xiaomei.wang，李一力，gaiqin.bai，wenfeng.zhang，吴永乐，sanghui_ilu，shengquan.nian，yanlong.hao，zhaojun0044，李永康，小豆子。

欢迎以任何形式为 DeepSparkHub 项目贡献。

---

### DeepSparkHub 23.12

#### 模型与算法

* 新增了 30 个算法模型。

<table>
    <tr align="left"><th colspan=6>PyTorch</th></tr>
    <tr>
        <td>ACNet</td>
        <td>Co-DETR</td>
        <td>ControlNet</td>
        <td>DBNet++</td>
        <td>DDPM</td>
        <td>Efficient Conformer V2</td>
    </tr>
    <tr>
        <td>Mask2Former</td>
        <td>Oriented RepPoints</td>
        <td>RepMLP</td>
        <td>RepViT</td>
        <td>RTMDet</td>
        <td>SOLOv2</td>
    </tr>
    <tr align="left"><th colspan=6>PaddlePaddle</th></tr>
    <tr>
        <td>BlazeFace</td>
        <td>ByteTrack</td>
        <td>DLRM</td>
        <td>DQN</td>
        <td>EfficientNetB0</td>
        <td>FastFCN</td>
    </tr>
    <tr>
        <td>FFM</td>
        <td>GAT</td>
        <td>GraphSAGE</td>
        <td>Pix2Pix</td>
        <td>PP-HumanSegV1</td>
        <td>Res2Net50_14w_8s</td>
    </tr>
    <tr>
        <td>SE_ResNet50_vd</td>
        <td>STDC</td>
        <td>PP-TTS-FastSpeech2</td>
        <td>Xception41</td>
        <td>xDeepFM</td>
        <td>XLNet</td>
     </tr>
</table>

* 新增了基于分布式训练框架的大语言模型训练示例。
  * Megatron-DeepSpeed LLaMA2-7B

#### 问题修复

* 修复了 YOLOv5 模型训练过程中数值类型报错问题。
* 修复了 ESRGAN，LIIF，TTSR 模型配置文件路径问题。
* 修复了 YOLOv3 模型安装脚本 sudo 报错问题。
* 修复了 SOLO 模型依赖的 yapf 模块版本问题。
* 修复了 YOLOF 模型 mmcv 版本兼容问题。
* 改进了 BERT 系列模型对本地离线运行的支持。
* 改进了 MMDetection 工具箱不同版本的安装流程。

#### 版本关联

DeepSparkHub 23.12 对应天数软件栈 3.1.0 版本。

#### 贡献者

感谢以下人员做出的贡献：

majorli，songjian，may，jun.zhao，wz50525，gaiqin_bai，郝燕龙，巩亚飞，张文风，li.ding，Asltw，吴永乐，westnight，shengquan.nian，la。

欢迎以任何形式为 DeepSparkHub 项目贡献。

---

### DeepSparkHub 23.09

#### 模型与算法

* 新增了 30 个算法模型。

<table>
    <tr align="left"><th colspan=5>PyTorch</th></tr>
    <tr>
        <td>BYOL</td>
        <td>InternImage</td>
        <td>MobileOne</td>
        <td>MoCoV2</td>
        <td>WSLD</td>
    </tr>
    <tr align="left"><th colspan=5>TensorFlow</th></tr>
    <tr>
        <td>AlexNet</td>
        <td>DeepLabV3-Plus</td>
        <td>FaceNet</td>
        <td>InceptionV3</td>
        <td>VGG</td>
    </tr>
    <tr align="left"><th colspan=5>MindSpore</th></tr>
    <tr>
        <td>CRNN</td>
        <td>InceptionV3</td>
        <td>MobileNetV3</td>
        <td>OpenPose</td>
        <td>ResNeXt50</td>
    </tr>
    <tr align="left"><th colspan=5>PaddlePaddle</th></tr>
    <tr>
        <td>DenseNet121</td>
        <td>GCN</td>
        <td>GPT2-Medium-EN</td>
        <td>HRNet-W32</td>
        <td>MobileNetV3_Large1.0</td>
    </tr>
    <tr>
        <td>MobileSeg</td>
        <td>OCRNet</td>
        <td>PP-ASR-Conformer</td>
        <td>PP-HumanSegV2</td>
        <td>PP-LCNet</td>
    </tr>
    <tr>
        <td>PP-LiteSeg</td>
        <td>PP-PicoDet</td>
        <td>PP-TTS-FastSpeech2</td>
        <td>PP-TTS-HiFiGAN</td>
        <td>ShuffleNetV2</td>
     </tr>
</table>

* 新增了基于分布式训练框架的大语言模型训练示例。
  * Colossal-AI LLaMA-7B
  * DeepSpeed ChatGLM-6B
* 新增了基于深度学习分子动力学套件的水分子模型训练示例。
  * DeePMD-kit water/se_e2_a

#### 问题修复

* 修复了 Stable Diffusion 模型的 accelerate 包版本问题。
* 修复了 PaddlePaddle GCN 模型的环境变量设置问题。
* 修复了 PyTorch ResNet50 模型的多机训练问题。
* 更新了 MindSpore DeepLabV3 模型 VOC 数据集链接。
* 新增了 DeepSparkHub 模型 REAME.md 文档参考模板。
* 优化了开源工具箱 Fairseq/MMDetection/WeNet 的模型存放路径和展示方式。

#### 版本关联

DeepSparkHub 23.09 对应天数软件栈 3.1.0 版本。

#### 贡献者

感谢以下人员做出的贡献：

majorli，zhaojun0044，songjian，gongyafei，gaiqin_bai，Asltw，张文风，吴永乐，丁力，tonychen，牛斯克，la。

欢迎以任何形式为 DeepSparkHub 项目贡献。

---

### DeepSparkHub 23.06

#### 模型与算法

添加了 30 个基于 PyTorch 框架的算法模型，新增了网络剪枝、自监督学习、知识蒸馏这 3 种模型类别。

<table>
    <tr>
        <th rowspan=4>PyTorch</th>
        <td>AlphaPose</td>
        <td>ArcFace</td>
        <td>Attention U-Net</td>
        <td>CBAM</td>
        <td>CosFace</td>
    </tr>
    <tr>
        <td>CspDarknet53</td>
        <td>CWD</td>
        <td>DDRNet</td>
        <td>FaceNet</td>
        <td>FasterNet</td>
    </tr>
    <tr>
        <td>MAE</td>
        <td>Network Slimming</td>
        <td>PointNet++</td>
        <td>RKD</td>
        <td>STDC</td>
    </tr>
    <tr>
        <td>UNet++</td>
        <td>YOLOv6</td>
        <td>YOLOv8</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <th>PyTorch (WeNet)</th>
        <td>Transformer</td>
        <td>U2++ Conformer</td>
        <td>Unified Conformer</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <th>PyTorch (MMDetection)</th>
        <td>ATSS</td>
        <td>Cascade R-CNN</td>
        <td>CornerNet</td>
        <td>DCNV2</td>
        <td>RepPoints</td>
    </tr>
    <tr>
        <th>PyTorch (Fairseq)</th>
        <td>BART</td>
        <td>Convolutional</td>
        <td>RoBERTa</td>
        <td>Transformer</td>
        <td></td>
    </tr>
</table>

30 个模型中有 12 个使用了开源工具箱，包括：

* Transformer，U2++ Conformer，Unified Conformer 模型基于开源的 WeNet 工具箱，可以便捷的执行数据集准备、模型训练/测试/导出任务。
* ATSS，Cascade R-CNN，CornerNet，DCNV2，RepPoints 模型基于开源的 MMDetection 工具箱，可以便捷的执行目标检测训练任务。
* BART，Convoluntional，RoBERTa，Transformer 模型基于开源的 Fairseq 工具箱，可以便捷的执行自然语言处理训练任务。

#### 问题修复

* 修复了 MobileNetV2 和 YOLOv5 模型参数问题。
* 修复了 LIIF 和 VGG16 模型 Python 依赖包缺失问题。
* 修复了 Stable Diffusion 模型的测试结果图片呈现问题。
* 更新了 DLRM 模型数据集获取链接。
* 新增了 Tacotron2、YOLOv5、SATRN 模型的性能指标输出。
* 新增了 FairMOT 模型的性能指标和精度指标输出。

#### 版本关联

DeepSparkHub 23.06 对应天数软件栈 3.0.0 版本。

#### 贡献者

感谢以下人员做出的贡献：

majorli，吴永乐，songjian，丁力，shengquan.nian，may，张文风，chenyingtony，yue.chang，westnight，fhfang，li-shi-kun。

欢迎以任何形式为 DeepSparkHub 项目贡献。

---

### DeepSparkHub 23.03

#### 模型与算法

新增了对 TensorFlow 和 MindSpore 的支持。新增了 35 个算法模型，具体如下。

<table>
    <tr><th colspan="5", align="left">TensorFlow</th></tr>
    <tr>
        <td>BERT</td>
        <td>ResNet50</td>
        <td>SSD</td>
        <td>VNet</td>
        <td>YOLOv3</td>
    </tr>
    <tr><th colspan="5", align="left">MindSpore</th></tr>
    <tr>
        <td>BERT</td>
        <td>DCGAN</td>
        <td>DeepLabV3</td>
        <td>GCN</td>
        <td>SSD</td>
    </tr>
    <tr><th colspan="5", align="left">PyTorch</th></tr>
    <tr>
        <td>BERT NER</td>
        <td>BERT Question<br>Answering</td>
        <td>BERT Text<br>Classification</td>
        <td>BERT Text<br>Summarization</td>
        <td>BEVFormer</td>
    </tr>
    <tr>
        <td>DBNet</td>
        <td>DeepSORT</td>
        <td>FCOS</td>
        <td>PointPillars</td>
        <td>RepVGG</td>
    </tr>
    <tr>
        <td>Retinaface</td>
        <td>SOLO</td>
        <td>Stable Diffusion</td>
        <td>YOLACT++</td>
        <td>YOLOv7</td>
    </tr>
    <tr><th colspan="5", align="left">PaddlePaddle</th></tr>
    <tr>
        <td>BiSeNetV2</td>
        <td>CenterNet</td>
        <td>DeepLabV3+</td>
        <td>DETR</td>
        <td>FCOS</td>
    </tr>
    <tr>
        <td>RepVGG</td>
        <td>ResNeSt50</td>
        <td>RetinaNet</td>
        <td>SOLOv2</td>
        <td>Swin<br>Transformer</td>
    </tr>
</table>

#### 问题修复

* 修复了 CenterNet 模型缺失 make.sh 文件的问题。
* 更新了 ResNet50 模型的运行脚本路径。
* 更新了 HashNeRF 模型的数据集准备和模型执行步骤。

#### 版本关联

DeepSparkHub 23.03 对应天数软件栈 3.0.0 版本。

#### 贡献者

感谢以下人员做出的贡献：

shengquan.nian，牛冠博，吴永乐，may，majorli6，yue.chang，wenfeng.zhang，丁力，xiaomei.wang，songjian，guanbo，cheneychen2023，Yili。

欢迎以任何形式为 DeepSparkHub 项目贡献。

---

### DeepSparkHub 22.12

#### 特性和增强

* SATRN，Conformer 和 ngp-nerf 模型更新 6 维度评测数据。
* DLRM 和 CPM 模型增加 checkpoint。
* Hashnerf 模型增加多卡运行支持。
* 新增 PaddlePaddle 框架模型 19 个。

| 模型名称         | 框架         | 数据集                    |
|------------------|--------------|---------------------------|
| googlenet        | PaddlePaddle | ImageNet                  |
| MobileNetV3      | PaddlePaddle | ImageNet                  |
| ResNet50         | PaddlePaddle | ImageNet                  |
| VGG16            | PaddlePaddle | ImageNet                  |
| Mask R-CNN       | PaddlePaddle | COCO                      |
| SSD              | PaddlePaddle | COCO                      |
| YOLOv3           | PaddlePaddle | COCO                      |
| PP-YOLOE         | PaddlePaddle | COCO                      |
| PSE              | PaddlePaddle | OCR_Recog                 |
| CRNN             | PaddlePaddle | LMDB                      |
| PP-OCR DB        | PaddlePaddle | ICDAR2015                 |
| DeepLab          | PaddlePaddle | COCO                      |
| UNet             | PaddlePaddle | CityScapes                |
| dnlnet           | PaddlePaddle | CityScapes                |
| BERT Pretraining | PaddlePaddle | MNLI                      |
| Ernie            | PaddlePaddle | corpus                    |
| Transformer      | PaddlePaddle | wmt14-en-de-pre-processed |
| DeepFM           | PaddlePaddle | Criteo_Terabyte           |
| Wide&Deep        | PaddlePaddle | Criteo_Terabyte           |

#### 问题修复

* ssd 模型执行 prepare.py 报错。([#I5Y00S](https://gitee.com/deep-spark/deepsparkhub/issues/I5Y00S))
* vqmivc 模型使用数据集问题。([#I63WFR](https://gitee.com/deep-spark/deepsparkhub/issues/I63WFR))
* APCNet 模型 readme 文档缺少数据集准备步骤。([#I63W7K](https://gitee.com/deep-spark/deepsparkhub/issues/I63W7K))
* GCNet 模型 Readme 文档缺少数据集存放位置描述。([#I63W8I](https://gitee.com/deep-spark/deepsparkhub/issues/I63W8I))
* Graph WaveNet 模型 Readme 问题。([#I63WCW](https://gitee.com/deep-spark/deepsparkhub/issues/I63WCW))
* 首页 readme 文档的 clip 模型链接有问题。([#I62HM3](https://gitee.com/deep-spark/deepsparkhub/issues/I62HM3))
* ConvNext,RetinaNet,ACmix readme 文档更新下载数据集。([#I6101Y](https://gitee.com/deep-spark/deepsparkhub/issues/I6101Y))
* semantic_segmentation 下模型的 readme 文档需要补充准备数据集步骤。([#I5Y01H](https://gitee.com/deep-spark/deepsparkhub/issues/I5Y01H))
* basicVSR++，basicVSR，LIIF，TTSR，TTVSR 模型 readme 文档问题。([#I63WBL](https://gitee.com/deep-spark/deepsparkhub/issues/I63WBL))
* RNN-T 模型执行报错。([#I64SU3](https://gitee.com/deep-spark/deepsparkhub/issues/I64SU3))
* ESRGAN 模型执行报错。([#I64SPT](https://gitee.com/deep-spark/deepsparkhub/issues/I64SPT))
* Point-BERT 模型运行报错。([#I64SWK](https://gitee.com/deep-spark/deepsparkhub/issues/I64SWK))
* RealBasicVSR 模型执行报错。([#I64STQ](https://gitee.com/deep-spark/deepsparkhub/issues/I64STQ))
* HRNet 模型运行提示缺少 json_tricks 等 python 依赖。([#I63W67](https://gitee.com/deep-spark/deepsparkhub/issues/I63W67))

#### 版本关联

DeepSparkHub 22.12 对应天数软件栈 2.3.0 版本。

#### 贡献者

感谢以下人员做出的贡献：

majorli，张文风，yufei.chen，jeff guo，李睿，sanghui_ilu，westnight，jianyong.jiang， may，Shikun Li，shengquan.nian，qiangzibro，hui.sang。

欢迎以任何形式为 DeepSparkHub 项目贡献。
