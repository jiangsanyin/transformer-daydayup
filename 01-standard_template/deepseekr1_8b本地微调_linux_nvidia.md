# 在 NVIDIA A40 上学习 LoRA 微调

这份指南面向 Ubuntu 20.04 LTS x86_64 和单张 NVIDIA A40。脚本用中文医疗问答对 DeepSeek-R1-Distill-Llama-8B 做监督微调（SFT），读入问题、推理文本和最终答案，训练后保存一份 LoRA 适配器。将脚本、模型目录和训练数据放到服务器，就可以在本地运行。 [对应脚本](./deepseekr1_8b本地微调_linux_nvidia.py)

## 1. PyTorch、PEFT 和 Unsloth 各自负责什么

| 库 | 在脚本中的作用 |
| --- | --- |
| PyTorch | 在 NVIDIA GPU 上执行前向计算、反向传播和参数更新 |
| PEFT | 为指定投影安装 LoRA 适配器，并提供适配器的保存和加载格式 |
| Unsloth | 加载适合训练的模型、通过 PEFT 安装 LoRA，并优化训练计算和梯度检查点 |
| Transformers | 通过 `Trainer` 处理批次、梯度累积、优化器、学习率和检查点 |
| bitsandbytes | 提供 4-bit 量化基座和 `adamw_8bit` 优化器 |

LoRA 是微调方法。脚本将基座权重保持在 4-bit 量化格式，并训练新增的 LoRA 参数，这就是此处的 QLoRA 用法。A40 上脚本优先使用 BF16 计算。**4-bit** 说的是基座权重如何存储，**BF16** 说的是运算使用的浮点精度。 [模型加载](./deepseekr1_8b本地微调_linux_nvidia.py#L248) · [QLoRA 论文](https://arxiv.org/abs/2305.14314)

## 2. 准备服务器、模型和数据

当前脚本需要 CUDA 版 PyTorch 能访问 NVIDIA GPU。它在加载权重前检查 `torch.cuda.is_available()` 和 `torch.version.cuda`。没有 NVIDIA GPU 或 GPU 对进程不可见时，脚本会退出，纯 CPU 的 Linux 服务器无法用这份脚本微调。 [GPU 检查](./deepseekr1_8b本地微调_linux_nvidia.py#L232)

### 2.1 安装 Python 依赖

先在服务器执行 `nvidia-smi`，确认能看到 NVIDIA A40，并检查驱动版本。下面使用 PyTorch 的 CUDA 12.4 预编译包，建议驱动为 `550.54.15` 或更新版本。A40 上已完成一次更新的组合使用 PyTorch 2.6.0/CUDA 12.4、xFormers 0.0.29.post3、Transformers 4.48.3 和 Unsloth 2025.2.5。xFormers 的 Python 3.12 Linux 包要求 glibc 2.28 或以上，Ubuntu 20.04 的 glibc 2.31 满足这一项。 [原 Notebook](./deepseekr1_8b本地微调.ipynb) · [PyTorch 历史版本安装说明](https://pytorch.org/get-started/previous-versions/) · [NVIDIA CUDA 12.4 Update 1 发布说明](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-toolkit-release-notes/index.html) · [CUDA 12.4 的 xFormers wheel 列表](https://download.pytorch.org/whl/cu124/xformers/)

直接激活已有的 Conda 环境 `py31213`。先从 PyTorch 的 CUDA 12.4 仓库安装 `torch`、`torchvision` 和 `xformers`，再从阿里云 PyPI 镜像安装训练依赖。第一组下载慢时，可将索引换为 `https://mirror.sjtu.edu.cn/pytorch-wheels/cu124/`，保留命令中的 CUDA 和包版本限定。第二组也可以使用 PyPI 官方索引 `https://pypi.org/simple`。 [上海交大 PyTorch 镜像](https://mirror.sjtu.edu.cn/docs/pytorch-wheels) · [阿里云 PyPI 镜像](https://developer.aliyun.com/mirror/pypi/)

```bash
conda activate py31213
python --version

# 第一组安装 CUDA 12.4 版 PyTorch 和配套的 xFormers。
python -m pip install --index-url https://download.pytorch.org/whl/cu124 \
  "torch==2.6.0+cu124" "torchvision==0.21.0+cu124" "xformers==0.0.29.post3"

# 第二组安装 LoRA 训练、4-bit 量化、数据处理和模型下载所需的包。
python -m pip install --index-url https://mirrors.aliyun.com/pypi/simple/ \
  "unsloth==2025.2.5" "unsloth-zoo==2025.2.6" \
  "transformers==4.48.3" "peft==0.14.0" "accelerate==1.3.0" \
  "trl==0.14.0" "bitsandbytes==0.45.2" "datasets==3.3.0" \
  "numpy==2.2.6" "huggingface-hub==0.28.1"
```

#### 在原有环境中处理依赖冲突

已有环境安装完成后，先用 `python -m pip check` 确认依赖。终端显示 `Successfully installed` 时，原有库仍可能留有版本冲突。此次在 `py31213` 中处理了以下几种情况。

- **Transformers 与 MLX LM 的要求冲突。** `mlx-lm 0.32.2` 需要 `transformers>=5.7.0`，此训练组合使用 `transformers==4.48.3`。文档锁定的 `huggingface-hub==0.28.1` 也与 Transformers 5.12.1 所需的 `huggingface-hub>=1.5.0,<2.0` 冲突。此次将 `py31213` 用于 A40 训练，并用 `python -m pip uninstall mlx-lm mlx-optiq` 清理了已装的 MLX 相关包。 [MLX LM 0.32.2 依赖](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/pyproject.toml) · [Transformers 5.12.1 依赖](https://github.com/huggingface/transformers/blob/v5.12.1/setup.py)
- **NumPy 1.26.4 与已装的科学计算库冲突。** 当时 `pip check` 列出的 SciPy、tifffile、contourpy 和 opencv-python-headless 都需要 NumPy 2.x。改用当前安装命令里的 `numpy==2.2.6` 后，这组冲突解除。
- **`protobuf==3.20.3` 与新版 W&B 和遥测库冲突。** 旧版 Unsloth Zoo 训练链使用的 Protobuf 版本可以保留。脚本设了 `report_to="none"`。此环境中查到的依赖链从 `wandb` 经由 OTLP HTTP 导出器，连接到 OpenTelemetry 和 Google 的 Protobuf 包。 [脚本的日志设置](./deepseekr1_8b本地微调_linux_nvidia.py#L319) · [Unsloth 关于旧版 Protobuf 约束的说明](https://github.com/unslothai/unsloth/issues/2910)

  先查这几个包的 `Required-by`。

  ```bash
  python -m pip show wandb opentelemetry-exporter-otlp-proto-http \
    opentelemetry-exporter-otlp-proto-common opentelemetry-proto googleapis-common-protos \
    | grep -E '^(Name|Required-by):'
  ```

  确认其他项目没有依赖或直接使用这些包后，再一起卸载这条导出链。

  ```bash
  python -m pip uninstall wandb opentelemetry-exporter-otlp-proto-http \
    opentelemetry-exporter-otlp-proto-common opentelemetry-proto googleapis-common-protos
  ```

- **导入 Unsloth 时出现 `Error patching SFTTrainer`。** TRL 0.15.0 将 `SFTTrainer` 的 `model` 改为必填参数，旧版 Unsloth 的补丁会把 `inspect._empty` 写进生成的代码，触发语法错误。将 TRL 固定为 `0.14.0` 后，这台 A40 已通过导入并完成单步训练。脚本的训练循环由 Transformers 的 `Trainer` 负责，Unsloth 导入时仍会处理 TRL 的补丁。 [TRL 0.14.0 的实现](https://github.com/huggingface/trl/blob/v0.14.0/trl/trainer/sft_trainer.py) · [Unsloth 的相关报错](https://github.com/unslothai/unsloth/issues/1673)

#### 检查安装结果

在同一个 `py31213` 环境里执行以下检查。`pip check` 应显示 `No broken requirements found.`，导入检查应显示 TRL 0.14.0、PyTorch 的 CUDA 版本 12.4 和 GPU 名称 NVIDIA A40。

```bash
python -m pip check
python -m xformers.info
python - <<'PY'
import torch
from unsloth import FastLanguageModel
from peft import PeftModel
import trl

assert torch.cuda.is_available(), "PyTorch 无法访问 NVIDIA GPU"
print("TRL:", trl.__version__)
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0), "BF16:", torch.cuda.is_bf16_supported())
PY
```

Triton 在运行时编译内核需要可用的 C 编译器。若服务器没有 GCC 或 Clang，可安装 Ubuntu 的 `build-essential`。 [Triton 3.2.0 的运行时编译代码](https://github.com/triton-lang/triton/blob/v3.2.0/python/triton/runtime/build.py)

### 2.2 选择可用的模型权重

`--model` 传入本地模型目录。目录里要有 `config.json`、词元化器文件，以及完整的 `model*.safetensors` 权重。本次 A40 实测复用了原 Notebook 的 Transformers 权重目录 `/opt/code_repos/AI_models/unsloth-DeepSeek-R1-Distill-Llama-8B/`，脚本用 `load_in_4bit=True` 加载。也可传入预量化的 **bitsandbytes 4-bit** 版本。 [模型加载](./deepseekr1_8b本地微调_linux_nvidia.py#L248) · [Unsloth 4-bit 模型配置](https://huggingface.co/unsloth/DeepSeek-R1-Distill-Llama-8B-bnb-4bit/blob/main/config.json)

如果命令报「请使用原始 Transformers Safetensors 或 bitsandbytes 4-bit 权重」，先检查传给 `--model` 的目录。Mac 上用的 `mlx-community` 4-bit 权重采用 MLX 格式，文件即使也叫 `.safetensors`，量化格式仍然不同。把 `--model` 换成兼容的本地模型目录即可，中文训练集可以继续使用。 [模型格式检查](./deepseekr1_8b本地微调_linux_nvidia.py#L88)

如果服务器还没有兼容的本地模型，可以使用前面安装环境中的 Hugging Face CLI 下载预量化版本。

```bash
huggingface-cli download unsloth/DeepSeek-R1-Distill-Llama-8B-bnb-4bit \
  --local-dir "$HOME/AI_models/DeepSeek-R1-Distill-Llama-8B-bnb-4bit"
```

已有 ModelScope CLI 时，也可以下载其模型库里的 bitsandbytes 4-bit 版本。下载后把 `--model` 指向 `--local_dir` 对应的目录。 [ModelScope 模型页](https://www.modelscope.cn/models/unsloth/DeepSeek-R1-Distill-Llama-8B-unsloth-bnb-4bit)

```bash
modelscope download --model unsloth/DeepSeek-R1-Distill-Llama-8B-unsloth-bnb-4bit \
  --local_dir "$HOME/AI_models/DeepSeek-R1-Distill-Llama-8B-unsloth-bnb-4bit"
```

### 2.3 选择训练数据

`--data` 接受 JSON 数组或 JSONL 文件。每条数据需要有三个非空字符串字段。若传入目录，脚本读取目录中的 `medical_o1_sft_Chinese.json`。使用已拆分的数据时，将 `--data` 指向 `medical_o1_sft_Chinese_15000_train.json`。 [数据读取](./deepseekr1_8b本地微调_linux_nvidia.py#L117)

| 字段 | 在训练样本中的位置 |
| --- | --- |
| `Question` | 填到中文提示词的「问题」部分 |
| `Complex_CoT` | 放在 `<think>` 和 `</think>` 之间 |
| `Response` | 放在 `</think>` 之后 |

脚本读取文件中的全部样本作为训练候选。实际处理多少样本取决于批次大小和更新次数。当前脚本的训练调用使用训练集，验证集和测试集可以留到独立评测时使用。 [中文提示模板](./deepseekr1_8b本地微调_linux_nvidia.py#L54) · [训练调用](./deepseekr1_8b本地微调_linux_nvidia.py#L322) · [评测的对照和评分方法](./deepseekr1_8b微调效果评测方案.md)

## 3. LoRA 怎样加到模型上

脚本调用 `FastLanguageModel.get_peft_model()`。PEFT 通过模块名匹配全部 Transformer 块中的七种投影。注意力部分有 `q_proj`、`k_proj`、`v_proj` 和 `o_proj`，前馈网络部分有 `gate_proj`、`up_proj` 和 `down_proj`。 [目标层](./deepseekr1_8b本地微调_linux_nvidia.py#L75) · [安装适配器](./deepseekr1_8b本地微调_linux_nvidia.py#L274)

以 `q_proj` 为例，原投影把 4096 维输入映射为 4096 维输出。LoRA 加了一条较窄的支路，先用矩阵 A 把输入映射到 16 维，再用矩阵 B 映射回 4096 维。两条支路的结果相加。原投影保持冻结，训练更新的是 LoRA 参数。单个 `q_proj` 的两块 LoRA 矩阵共有 `4096 × 16 + 16 × 4096 = 131072` 个参数。 [基座模型配置](https://huggingface.co/unsloth/DeepSeek-R1-Distill-Llama-8B/blob/main/config.json) · [PEFT LoRA 文档](https://huggingface.co/docs/peft/v0.14.0/en/package_reference/lora)

| LoRA 设置 | 含义 |
| --- | --- |
| `r=16` | 支路中间的维度是 16，决定适配器的参数量 |
| `lora_alpha=16` | 标准 LoRA 使用 `lora_alpha / r` 作为倍率，这里是 1 |
| `lora_dropout=0.0` | 关闭 LoRA 支路里的随机丢弃 |
| `bias="none"` | 训练时不更新原层的偏置 |

### 3.1 为什么可训练参数是 41,943,040

模型有 **32 个 Transformer 块**。每个块的七个投影都各有一对独立的 LoRA 矩阵。用行向量右乘的写法 `X @ A @ B`，输入为 `n × d_in` 时，A 的尺寸是 `d_in × 16`，B 的尺寸是 `16 × d_out`，所以每个投影新增 **`16 × (d_in + d_out)`** 个参数。若直接打印 PEFT 的 `lora_A.weight` 和 `lora_B.weight`，PyTorch 的线性层按 `[输出维度, 输入维度]` 存储权重，显示的尺寸会和这个右乘写法互为转置。 [PEFT 的 LoRA 实现](https://github.com/huggingface/peft/blob/v0.14.0/src/peft/tuners/lora/layer.py)

基座的隐藏维度是 4096，有 32 个查询头和 8 个键值头，每个头是 128 维，因此 `k_proj` 和 `v_proj` 输出 `8 × 128 = 1024` 维。前馈网络的中间维度是 14336。 [模型配置](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/blob/main/config.json) · [Llama 投影实现](https://github.com/huggingface/transformers/blob/v4.48.3/src/transformers/models/llama/modeling_llama.py)

| 一个块中的投影 | 数量 | 输入 → 输出 | 每个投影新增的 A、B 尺寸 | 每个投影的参数量 |
| --- | ---: | --- | --- | ---: |
| `q_proj`、`o_proj` | 2 | 4096 → 4096 | 4096 × 16、16 × 4096 | 131,072 |
| `k_proj`、`v_proj` | 2 | 4096 → 1024 | 4096 × 16、16 × 1024 | 81,920 |
| `gate_proj`、`up_proj` | 2 | 4096 → 14336 | 4096 × 16、16 × 14336 | 294,912 |
| `down_proj` | 1 | 14336 → 4096 | 14336 × 16、16 × 4096 | 294,912 |

同一行里的两个投影各有自己的一对矩阵。输入中的 `n` 表示词元向量数，同一对矩阵会应用到每个词元上，因此参数量与 `n` 无关。把每块中 7 对矩阵、共 14 个矩阵的元素数加起来，再乘以 32 个块，即得训练日志中的数值。

```text
一个块 = 2 × 131,072 + 2 × 81,920 + 3 × 294,912
       = 1,310,720
全部块 = 32 × 1,310,720 = 41,943,040
```

这里的 `16` 已经在每个矩阵的形状中计入了，最后的乘数只取 Transformer 块数。 [脚本打印可训练参数的位置](./deepseekr1_8b本地微调_linux_nvidia.py#L288)

## 4. 从一条样本到一次参数更新

### 4.1 词元、标签和损失掩码

词元化器把提示词、推理和答案转换成数字 ID。脚本在序列末尾缺少 EOS（序列结束词元）时补上一个，再按 `--max-seq-length` 截断。喂给模型的 `input_ids` 保留训练所见的上下文，`labels` 决定哪些目标词元参与计分。因果语言模型在计算损失时把输入和标签错开一位，用前面的真实词元预测下一个词元。 [编码和标签构造](./deepseekr1_8b本地微调_linux_nvidia.py#L142)

- **省略 `--mask-prompt`** 时，`labels` 复制真实的词元序列。模型从预测第二个词元起计分，提示词和问题也参与损失。
- **加上 `--mask-prompt`** 时，脚本分开编码提示前缀和回答，把前缀对应的标签设为 `-100`。提示词和问题仍在 `input_ids` 中。模型可以看到它们，交叉熵只对保留的推理、答案和结束标记计分。若前缀本身已经占满长度上限，脚本会指出样本编号。
- **同一批中的补齐位置** 由 `DataCollatorForSeq2Seq` 处理。它生成 `attention_mask`，并把补齐的标签设为 `-100`。两种损失模式都跳过这些填充标签。 [批次补齐](./deepseekr1_8b本地微调_linux_nvidia.py#L292) · [Transformers 的批次整理器](https://huggingface.co/docs/transformers/main_classes/data_collator#transformers.DataCollatorForSeq2Seq)

例如，开启提示词掩码后，一条简化样本可以这样表示。

```text
input_ids    [前缀1, 前缀2, 推理1, 答案1, EOS, PAD]
labels       [ -100,  -100, 推理1, 答案1, EOS, -100]
```

预测「推理1」时，模型已经看到了「前缀1」和「前缀2」。模型在训练时使用样本里真实的前文，这是教师强制。运行 `--demo` 时，模型才从问题出发逐个生成新词元。 [演示生成](./deepseekr1_8b本地微调_linux_nvidia.py#L177)

### 4.2 小批次与优化器更新

每个小批次先计算损失，再反向计算 LoRA 参数的梯度。脚本把梯度累积步数设为 4。一次完整更新先处理四个小批次，再调用一次 bitsandbytes 的 `adamw_8bit` 优化器。开启的 Unsloth 梯度检查点会在反向时重算部分前向结果，以减少显存占用。 [训练参数](./deepseekr1_8b本地微调_linux_nvidia.py#L298)

| 参数 | 默认设置 |
| --- | --- |
| `--batch-size` | 每个小批次 2 条样本，丢弃凑不满的尾批 |
| `--steps` | 最多执行 60 次优化器更新 |
| `--max-seq-length` | 2048 个词元，超长样本尾部的答案和 EOS 也可能被截掉 |
| 学习率 | `2e-4`，预热步数是 `min(5, steps - 1)`，之后线性衰减 |
| 训练日志 | 第一次更新后记录，然后每 10 次更新记录一次 |

使用 `--batch-size 1 --steps 1` 且有足够样本时，会处理 4 个小批次，再更新一次优化器。正式训练的单卡配置为 `--batch-size 5 --steps 750`。每个小批次 5 条样本，每次更新累计处理 `5 × 4 = 20` 条样本。对 15,000 条样本，一轮包含 `15000 / 5 = 3000` 个小批次，正好对应 `3000 / 4 = 750` 次更新。日志中的进度 `18/750` 按优化器更新次数计。

## 5. 跑一次并查看保存结果

### 5.1 在 A40 上试跑一次更新

把脚本复制到服务器后，在脚本所在目录运行，并按你本机的位置设置模型和训练数据路径。先用单独的输出目录做单步试跑。

```bash
conda activate py31213

model_dir="/opt/code_repos/AI_models/unsloth-DeepSeek-R1-Distill-Llama-8B"
train_data="/实际路径/medical_o1_sft_Chinese_15000_train.json"

python "deepseekr1_8b本地微调_linux_nvidia.py" \
  --model "$model_dir" --data "$train_data" \
  --batch-size 1 --steps 1 --mask-prompt \
  --output "./DeepSeek-R1-A40-smoke"
```

本次实际单步试跑使用了同一基座和 `--batch-size 1 --steps 1`，当时省略了 `--mask-prompt`。A40 以 BF16 完成了 4 个小批次和 1 次更新，日志记录的训练阶段耗时约 **8.34 秒**，随后写出了适配器。模型加载和数据编码在这段训练计时之前。

- **单步日志的 `learning_rate: 0.0`。** 试跑只有一步，预热步数为 0。优化器用初始学习率 `2e-4` 完成更新，线性调度器随后降到 0，日志记录的是更新后的学习率。 [训练循环的调用顺序](https://github.com/huggingface/transformers/blob/v4.48.3/src/transformers/trainer.py) · [线性学习率调度](https://github.com/huggingface/transformers/blob/v4.48.3/src/transformers/optimization.py)
- **Linux 5.4.0 内核警告。** Accelerate 会在内核低于 5.5.0 时提醒可能发生进程挂起。本次单步更新和保存均已完成，正式训练的进度也已从 0 开始推进。 [Accelerate 的内核检查](https://github.com/huggingface/accelerate/blob/v1.3.0/src/accelerate/utils/other.py)

### 5.2 正式训练 15,000 条样本

确认试跑写出了 `adapter_model.safetensors` 后，沿用上面设好的 `model_dir` 和 `train_data`，用以下命令训练一轮。此配置已经在 A40 上进入训练循环并输出了损失。开启 `--mask-prompt` 后，训练损失只统计保留下来的推理、答案和结束标记。

```bash
python "deepseekr1_8b本地微调_linux_nvidia.py" \
  --model "$model_dir" --data "$train_data" \
  --batch-size 5 --steps 750 --mask-prompt
```

### 5.3 查看输出与后续评测

加上 `--demo` 可以让脚本在训练前后用同一道问题生成回答。两次演示使用相同提示词和贪心解码，最多各生成 1200 个新词元，也受 `--max-seq-length` 所剩空间限制。要评估对新题的效果，使用留出的题目，在同样的设置下对比基座模型和加载适配器的模型。 [演示实现](./deepseekr1_8b本地微调_linux_nvidia.py#L177) · [评测的对照和评分方法](./deepseekr1_8b微调效果评测方案.md)

| 输出 | 用途 |
| --- | --- |
| `adapter_model.safetensors` | PEFT 格式的 LoRA 适配器权重 |
| `adapter_config.json` | PEFT 适配器配置，例如秩、缩放参数和目标层 |
| 词元化器文件 | 后续推理时复用同一套分词规则 |
| `checkpoint-25/` 等 | Transformers 的训练检查点，编号按优化器更新次数计。默认每 25 次更新保存，检查点还包含训练状态 |

默认输出目录是 `./DeepSeek-R1-Medical-COT-linux-nvidia`。正常训练结束时，脚本会在输出根目录保存适配器和词元化器，并打印「LoRA 适配器已保存」。单独启动推理时，先加载训练时用的同一份 Transformers 基座，再通过 `PeftModel.from_pretrained(base_model, adapter_dir)` 装上适配器。 [最终保存](./deepseekr1_8b本地微调_linux_nvidia.py#L325) · [PEFT 保存与加载说明](https://huggingface.co/docs/peft/v0.14.0/en/developer_guides/checkpoint)
