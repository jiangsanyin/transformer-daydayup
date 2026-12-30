# 在 Mac 上学习 LoRA 微调——以 DeepSeek R1 8B 为例

这份指南使用 Apple Silicon Mac 上的 MLX LM 和 Metal GPU 微调脚本。从一条训练数据出发，看看它怎样变成模型可以学习的词元、训练时有哪些参数发生变化，以及最后保存了什么。 [对应脚本](./deepseekr1_8b本地微调_mac.py)

## 1. 这个脚本在训练什么

**微调**是在已有模型上继续训练，让它更适应特定任务。这里的**基座模型**是已经预训练好的 DeepSeek-R1-Distill-Llama-8B。脚本给它看中文医疗问答的示例，每条示例包含问题、推理文本和最终答案。这是一种**监督微调**（SFT），训练数据提供了希望模型学习的文本。

**LoRA**（Low-Rank Adaptation，低秩适配）决定了要训练哪些参数。脚本将基座模型的参数冻结，在指定线性层上添加较小的可训练矩阵。这些矩阵合在一起就是 **LoRA 适配器**。用 MLX 4-bit 权重时，基座继续以量化形式存储，训练更新的是适配器参数。量化减少基座权重占用的内存，LoRA 减少需要训练的参数。 [LoRA 原论文](https://arxiv.org/abs/2106.09685) · [QLoRA 原论文](https://arxiv.org/abs/2305.14314) · [MLX LM 微调文档](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/LORA.md)

### 1.1 微调框架——MLX LM

本脚本使用的**微调框架是 MLX LM**。它的安装包叫 `mlx-lm`，在 Python 里用 `mlx_lm` 导入。脚本通过自己的 `train_lora()` 准备模型和损失函数，再交给 MLX LM 的 `train()` 训练和保存适配器。 [脚本中的训练调用](./deepseekr1_8b本地微调_mac.py#L334) · [MLX LM 官方说明](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/README.md)

**LoRA** 是脚本采用的微调方法，决定哪些权重参与训练。**MLX** 是 MLX LM 依赖的底层计算框架，负责矩阵乘法和梯度计算等运算，并可利用 Apple Silicon 的 GPU。 [LoRA 原论文](https://arxiv.org/abs/2106.09685) · [MLX 官方文档](https://ml-explore.github.io/mlx/build/html/index.html)

| 脚本中的函数 | 在本次微调里负责什么 |
| --- | --- |
| `load_model()` | 用 MLX LM 从本地目录读入 DeepSeek 的权重。 |
| `PreTrainedTokenizerFast.from_pretrained()` | 用 Transformers 读取模型附带的分词规则，在文字和模型处理的数字编号之间转换。 |
| `train_lora()` | 按配置装上 LoRA、选择损失函数，再调用 MLX LM 的 `train()` 更新并保存适配器。 |
| `generate()` | 根据提示词生成回答。启用 `--demo` 时，脚本用它展示微调前后的输出。 |

顺着这些调用读代码，就能看到模型怎样从磁盘上的权重变成一个可训练的模型，以及训练结束后怎样用它生成回答。 [模型加载与训练前演示](./deepseekr1_8b本地微调_mac.py#L283) · [训练后演示](./deepseekr1_8b本地微调_mac.py#L337)

## 2. LoRA 原理——给线性层加一条可训练分支

以模型的 `q_proj` 为例。它是注意力模块中生成查询向量的一次线性变换，输入和输出各有 4096 个数。加了 LoRA 后，同一个输入经过两条分支，两条分支的结果相加。 [基座模型配置](https://huggingface.co/mlx-community/DeepSeek-R1-Distill-Llama-8B-4bit/blob/main/config.json) · [MLX LoRA 实现](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/lora.py#L70-L98)

```mermaid
flowchart LR
    X["输入 x"] --> Base["原 q_proj<br/>4096 → 4096，冻结"]
    X --> A["矩阵 A<br/>4096 → 16，可训练"]
    A --> B["矩阵 B<br/>16 → 4096，可训练"]
    B --> S["乘以 scale"]
    Base --> Sum["相加"]
    S --> Sum
    Sum --> Y["输出 y"]
```

MLX 源码里的计算可以写成 `y = 原线性层(x) + scale × ((x @ A) @ B)`。`@` 表示矩阵乘法。A 先把输入映射到 16 维，B 再把它映射回 4096 维，因此两条分支的输出可以相加。这里的 `rank=16` 就是中间的维度，两个矩阵乘起来得到的权重增量的秩最多为 16。

| 单个 `q_proj` 的参数 |                              数量 |
| --------------- | ------------------------------: |
| 原权重矩阵           |        4096 × 4096 = 16,777,216 |
| LoRA 的 A 和 B    | 4096 × 16 + 16 × 4096 = 131,072 |

这条 LoRA 分支的参数量是原矩阵的 **1/128**。初始化时，MLX 随机生成 A，把 B 设为零，因此附加分支一开始输出零。训练开始后，模型的预测误差通过反向传播形成梯度，优化器用梯度逐步调整 A 和 B。 [MLX LoRA 实现](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/lora.py#L70-L98)

脚本将这种分支加到全部 Transformer 块中的七种指定投影上。注意力模块使用 `q_proj`、`k_proj`、`v_proj` 和 `o_proj`，前馈网络使用 `gate_proj`、`up_proj` 和 `down_proj`。配置中的 `scale=1.0` 表示按原倍率加入 LoRA 分支的输出，`dropout=0.0` 表示关闭该分支的随机丢弃。 [目标模块 `LORA_KEYS`](./deepseekr1_8b本地微调_mac.py#L78) · [LoRA 参数](./deepseekr1_8b本地微调_mac.py#L331)

DeepSeek-R1-Distill-Llama-8B 基于 Llama 3.1 8B，采用仅解码器（Decoder-Only）架构。它的前馈网络使用 SwiGLU。两个投影并行读取同一个输入，先对 `gate_proj` 的输出应用 SiLU，再与 `up_proj` 的输出逐元素相乘，最后由 `down_proj` 投影回原维度。可写成 `down_proj(silu(gate_proj(x)) * up_proj(x))`。 [DeepSeek 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B) · [MLX LM 的 Llama 实现](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/llama.py) · [相关学习笔记](https://github.com/datawhalechina/hugging-infra/blob/main/topic_discussion/inference_optimization/02_prefill_and_attention_kernel.md)

### 2.1 MLX LM 怎样把原层换成 LoRA 层

脚本的 `train_lora()` 先冻结基座参数，再调用 MLX LM 的 `linear_to_lora_layers()` 安装 LoRA。下面以第 0 个 Transformer 块的 `q_proj` 为例，跟一遍从查找目标层到替换模块的过程。 [脚本中的冻结和安装代码](./deepseekr1_8b本地微调_mac.py#L195)

1. **选出要处理的块和模块。** 脚本将 `num_layers` 固定为 `-1`，会遍历全部 Transformer 块。在 MLX LM 中，将该配置设为正整数（例如 `4`），会从靠近输出端的最后四个块中选择目标模块。对每个选中的块，`l.named_modules()` 返回模块路径和对象，例如 `("self_attn.q_proj", 原 q_proj 对象)`。列表推导式用 `k in keys` 筛出 `LORA_KEYS` 中的模块。 [脚本的选层配置](./deepseekr1_8b本地微调_mac.py#L307) · [MLX LM 的选层代码](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/utils.py#L113-L116)
2. **为每个匹配的模块创建包装对象。** 如果模块自己提供了 `to_lora()`，普通 LoRA 可以交给模块自行转换。当前模型的普通线性层和量化线性层由 `LoRALinear.from_base()` 包装。新对象用 `self.linear` 保留原层，并持有自己的一对矩阵 `lora_a` 和 `lora_b`。列表 `lora_layers` 里的每一项都是 `(模块路径, 新对象)`。这时新对象已经创建，原块还没有换上它。 [适配器选择逻辑](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/utils.py#L67-L93) · [`LoRALinear.from_base()`](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/lora.py#L11-L32)
3. **把点号路径还原成嵌套字典。** `tree_unflatten(lora_layers)` 先按第一个点拆开路径，把 `"self_attn.q_proj"` 分成 `"self_attn"` 和 `"q_proj"`。这时临时的 `children["self_attn"]` 里装的是一组 `(子模块名, 对象)` 二元组。函数再递归处理每一组，最终返回嵌套字典。下面只展示两个目标层，`q_proj_lora` 和 `gate_proj_lora` 代表已经创建的对象。 [`tree_unflatten()` 源码](https://github.com/ml-explore/mlx/blob/v0.32.4/python/mlx/utils.py#L195-L250)

   ```python
   lora_layers = [
       ("mlp.gate_proj", gate_proj_lora),
       ("self_attn.q_proj", q_proj_lora),
   ]

   # tree_unflatten(lora_layers) 返回
   {
       "mlp": {"gate_proj": gate_proj_lora},
       "self_attn": {"q_proj": q_proj_lora},
   }
   ```

4. **把新对象原地装回当前块。** `l.update_modules(...)` 按字典中的路径，把 `l.self_attn.q_proj` 换成 `q_proj_lora`。原线性层仍可通过 `l.self_attn.q_proj.linear` 找到。上层继续调用 `self.q_proj(x)`，这次会进入 `LoRALinear.__call__()`，将原层输出与 LoRA 分支输出相加。训练中的梯度更新作用在新增的 A、B 矩阵上。 [模块替换处](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/utils.py#L113-L116) · [替换后的前向计算](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/lora.py#L95-L98)

## 3. 从本地文件到一次参数更新

### 3.1 检查模型和数据

`--model` 指向本地模型目录。脚本先检查 `config.json` 中的 `model_type` 是否为 `llama`，再检查 Safetensors 权重文件。若有分片索引，还会核对索引列出的文件是否齐全。本文用 MLX 4-bit 权重演示，脚本也可加载兼容的未量化 Safetensors 权重。bitsandbytes 4-bit 权重会在检查时被拒绝。 [模型检查](./deepseekr1_8b本地微调_mac.py#L97) · [模型加载](./deepseekr1_8b本地微调_mac.py#L283)

脚本用 `PreTrainedTokenizerFast.from_pretrained(model_dir, local_files_only=True)` 读取本地词元化器，沿用模型附带的 `tokenizer.json` 中的字节级分词规则。这样可以避开部分 Transformers 5 版本自动使用 `LlamaTokenizer` 时覆盖预分词规则的问题。 [词元化器加载](./deepseekr1_8b本地微调_mac.py#L272) · [Transformers 相关问题](https://github.com/huggingface/transformers/issues/45488)

`--data` 可以传入 JSON 或 JSONL 文件。传入目录时，脚本查找其中的 `medical_o1_sft_Chinese.json`。脚本读入全部样本作为训练候选，每条需要三个非空文本字段。 [数据读取](./deepseekr1_8b本地微调_mac.py#L126)

| 字段 | 拼接后的用途 |
| --- | --- |
| `Question` | 填入中文提示词模板的 `### 问题` 部分 |
| `Complex_CoT` | 放进 `<think> ... </think>`，作为训练样本提供的推理文本 |
| `Response` | 接在 `</think>` 后面，作为最终答案 |

### 3.2 编码整条样本，再把输入和目标错开一位

省略 `--mask-prompt` 时，`TextDataset.process()` 会把整条 `text` 编码成词元 ID 列表。词元可以是一个字、词的一部分或标点。它检查最后一个 ID，如果还不是 EOS（序列结束词元）的 ID，就追加一个。这个 EOS 位于 **Response 之后**。处理后的样本是 `(词元 ID 列表, 0)`，第二项是计算损失时使用的前缀偏移量。 [样本拼接](./deepseekr1_8b本地微调_mac.py#L150) · [MLX LM 的 `TextDataset.process()`](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/datasets.py#L28-L32)

训练时，默认损失函数取 `batch[:, :-1]` 作为模型输入，取 `batch[:, 1:]` 作为目标。下面把提示词、问题和 `<think>` 简化为两个词元 `P1`、`P2`，用 `C1`、`C2` 表示数据里的推理词元，`R1`、`R2` 表示答案词元。为便于阅读，假设样本没有填充或截断。 [默认损失函数](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/trainer.py#L88-L101)

```text
完整序列  [P1, P2, C1, C2, </think>, R1, R2, EOS]
模型输入  [P1, P2, C1, C2, </think>, R1, R2     ]
预测目标  [P2, C1, C2, </think>, R1, R2, EOS     ]
```

预测 `C1` 的位置可以看到包含完整问题的前缀。预测 `C2` 的位置使用的是数据集里真实的 `C1`，即使模型在上一位置更倾向于预测别的词元也是如此。这叫**教师强制（Teacher Forcing）**。因果注意力限制了每个位置所能看到的内容，因此一次前向计算就能得到所有位置的预测。运行 `--demo` 时走的是**自回归推理**，模型每生成一个词元，就把它接到已有序列后面，再预测下一个。 [默认损失函数](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/trainer.py#L88-L101) · [演示中的 `generate()` 调用](./deepseekr1_8b本地微调_mac.py#L342)

#### 3.2.1 用 `--mask-prompt` 选择哪些词元计分

省略参数时，脚本直接使用 `default_loss()`，从预测第二个词元开始，提示词、问题、推理和答案的预测位置都可计分。MLX LM 0.32.2 的掩码包含上界，因此当样本后面有填充位时，默认分支还会把紧跟真实序列的第一个填充位计入损失。加上 **`--mask-prompt`** 后，提示词和问题依然作为输入，脚本只给截断后保留的推理、答案和结束标记计分，同时修正掩码的上界。**损失掩码（loss mask）** 决定哪些预测位置计入损失。 [命令行开关](./deepseekr1_8b本地微调_mac.py#L237) · [损失函数选择](./deepseekr1_8b本地微调_mac.py#L222)

1. **先找出计分起点。** 脚本把中文指令、问题和开头的 `<think>` 放在前缀，把推理、`</think>` 和最终答案放在后缀。两部分分别编码，去掉前缀末尾可能出现的 EOS，必要时在后缀末尾补 EOS，再拼回完整的词元序列。如果前缀占 150 个词元，它覆盖下标 `0` 到 `149`，第一个要计分的词元就在下标 `150`。 [前缀和后缀的划分](./deepseekr1_8b本地微调_mac.py#L150) · [分词和起点计算](./deepseekr1_8b本地微调_mac.py#L159)
2. **再看批次提供的 `lengths`。** 它每行对应一条样本，格式是 `[计分起点, 真实词元数]`。右边的数字是截断后的长度，批次对齐时补上的 `PAD` 不计入这个长度。默认上限是 2048 个词元。如果前缀长到截断后没有回答词元可计分，脚本会提示增大 `--max-seq-length`。 [MLX LM 的批次处理](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/trainer.py#L104-L175) · [截断检查](./deepseekr1_8b本地微调_mac.py#L168)
3. **最后把词元数换成结束下标。** 在 MLX LM 0.32.2 里，`default_loss()` 会把终点也算进去。从下标 `0` 开始数，若真实序列有 4 个词元，最后一个真实词元的下标是 `3`。因此，`masked_loss()` 用 `lengths - mx.array([0, 1])` 保持起点不变，只把每条样本的第二个数字减一，避免把紧跟在真实词元后面的填充位计入损失。 [脚本里的 `masked_loss()`](./deepseekr1_8b本地微调_mac.py#L190) · [MLX LM 的掩码条件](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/trainer.py#L88-L101)

用一条简化样本看这两个数字如何配合。假设前缀和各段内容都用一个词元表示。

| 词元下标 | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| 内容 | 提示前缀 | 推理 | 答案 | EOS | PAD |
| 开启掩码后是否计分 | 否 | 是 | 是 | 是 | 否 |

```text
批次传入的 lengths                 [[1, 4]]
减去 [0, 1] 后交给 default_loss()   [[1, 3]]
```

### 3.3 从 `train_lora()` 进入训练循环

装好 LoRA 层后，脚本的 `train_lora()` 打印训练设置和可训练参数的数量及占比，写入 `adapter_config.json`，然后创建 AdamW 优化器并组好 `TrainingArgs`。它直接调用 MLX LM 的 `train()`，把模型、优化器、训练数据和选定的损失函数一起传给训练循环。 [准备训练](./deepseekr1_8b本地微调_mac.py#L181) · [调用 MLX LM 的 `train()`](./deepseekr1_8b本地微调_mac.py#L208)

`train()` 先用 `nn.value_and_grad(model, loss)` 得到一个可以同时求损失和梯度的函数。进入循环后，每个小批次都会调用一次 `step()`。在 `(lvalue, toks), grad = loss_value_and_grad(model, *batch)` 中，`*batch` 将词元数组和构造掩码所用的位置范围分别传给损失函数。返回值可以这样理解。 [梯度函数和 `step()`](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/trainer.py#L236-L261)

| 变量 | 记录的内容 |
| --- | --- |
| `lvalue` | 当前小批次的平均交叉熵损失 |
| `toks` | 掩码选中参与损失计算的目标位置数，即 `mask.sum()` |
| `grad` | 这次损失对可训练参数的梯度。在本脚本中，它包含各个 LoRA 层的 A、B 矩阵对应的梯度数组 |

例如，把一条无填充的样本简化为 `[猫, 喜欢, 睡觉, EOS]`。它有三个下一词元预测目标。假设模型分别给正确目标「喜欢」「睡觉」「EOS」分配了 `0.8`、`0.5`、`0.25` 的概率，那么 `toks = 3`。每个位置的损失是 `-ln(正确目标的概率)`，取平均得到 `lvalue = -(ln(0.8) + ln(0.5) + ln(0.25)) / 3 ≈ 0.768`。 [默认损失函数](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/trainer.py#L88-L101)

### 3.4 累积梯度，再由 AdamW 更新适配器

`grad` 是一棵按模块和参数组织的嵌套结构。`tree_map(lambda x, y: x + y, grad, prev_grad)` 会沿相同路径，把当前小批次的梯度数组与之前累积的梯度数组逐元素相加。例如，`q_proj.lora_a` 的梯度只与同一层的 `lora_a` 梯度相加。

以 `--batch-size 1`、`grad_accumulation_steps=4` 为例，每个小批次只有一条样本。训练循环调用 `step()` 时，通过 `it % grad_accum_steps == 0` 决定这一批是否触发更新。 [梯度累积与优化器更新](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/trainer.py#L248-L261) · [主循环传入更新条件](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/trainer.py#L322-L331)

| 小批次编号 `it` | 这次 `step()` 的结果 |
| ---: | --- |
| 1 | 计算并暂存梯度 `g1` |
| 2 | 暂存 `g1 + g2` |
| 3 | 暂存 `g1 + g2 + g3` |
| 4 | 用 `(g1 + g2 + g3 + g4) / 4` 调用一次 AdamW，然后返回 `None` 清空累积 |

第 5 个小批次用更新后的 LoRA 参数开始下一次梯度累积。`optimizer.update(model, grad)` 构建参数更新所需的运算，随后训练循环调用 `mx.eval(state, ...)`，让 MLX 完成新参数和优化器状态中仍待求值的运算。两处代码共同完成一次优化器更新，进度条则在每个小批次的求值结束后推进。 [MLX 官方训练示例](https://ml-explore.github.io/mlx/build/html/usage/compile.html#compiling-training-graphs)

| 参数 | 脚本中的设置与含义 |
| --- | --- |
| `--batch-size` | 默认 2，每个小批次放 2 条样本 |
| `grad_accumulation_steps` | 固定为 4，累计四个小批次后更新一次 |
| `--steps` | 默认 60，表示更新 60 次，共处理 240 个小批次 |
| `--max-seq-length` | 默认 2048，超过上限的序列会截断，答案和 EOS 也可能随之截掉 |
| 学习率 | 预热步数设为 `min(5, steps - 1)`，预热至 `2e-4` 后线性衰减。`--steps 1` 跳过预热 |
| `grad_checkpoint` | 已开启。反向传播时重算部分中间结果，以额外计算换取较低的内存占用 |

脚本用 `iters = args.steps * grad_accumulation_steps` 把优化器更新次数换算成小批次数。使用 `--batch-size 1` 时，`--steps 1` 会处理 4 条样本，默认的 60 次更新会处理 240 条。这里计的是样本被处理的次数。MLX LM 从读入的数据构造完整小批次，跳过凑不满一批的余数，并打乱批次顺序。超过一轮能提供的批次数后，会重新遍历这些批次，因此可能重复处理某些样本。 [脚本的小批次数换算](./deepseekr1_8b本地微调_mac.py#L310) · [MLX LM 的批次迭代](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/trainer.py#L104-L175)

例如，对 15,000 条样本使用 `--batch-size 5 --steps 750`，一轮提供 `15000 / 5 = 3000` 个小批次，正好对应 `3000 / 4 = 750` 次更新。

## 4. 训练结束后保存什么

默认输出目录是运行命令时所在目录下的 `DeepSeek-R1-Medical-COT/`，也可以用 `--output` 指定目录。 [输出参数](./deepseekr1_8b本地微调_mac.py#L232) · [MLX LM 适配器用法](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/LORA.md)

| 文件 | 内容 |
| --- | --- |
| `adapters.safetensors` | 在定期保存和正常训练结束时写入的 LoRA 权重 |
| `adapter_config.json` | 开始训练前写入的配置，包括 LoRA 的秩、目标层、小批次大小，以及 `mask_prompt` 的开关状态 |
| `0000100_adapters.safetensors` 等 | 默认每处理 100 个小批次保存一份快照。`0000100` 对应第 100 个小批次，也就是第 25 次优化器更新 |

因此，试跑时先看到 `adapter_config.json`，只能确认脚本已写入训练配置。等终端提示训练结束，并确认本次运行写出了 `adapters.safetensors`，才能确认试跑已保存适配器。 [脚本写入配置的位置](./deepseekr1_8b本地微调_mac.py#L203)

在项目已有的输出中，第 0 层 `q_proj` 的 `lora_a` 形状为 `[4096, 16]`，`lora_b` 为 `[16, 4096]`，正好对应第 2 节的两块矩阵。 [MLX 适配器保存逻辑](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/trainer.py#L367-L380)

本次训练结束后，内存里的 `model` 已经带有更新后的适配器，`--demo` 调用 `model.eval()` 切到推理模式后就可以直接生成。在**另一次启动**中做推理时，先载入同一套基座权重和分词器，再用 `mlx_lm.utils.load_adapters()` 把磁盘上的适配器装回新加载的模型。 [本次训练后的推理代码](./deepseekr1_8b本地微调_mac.py#L337) · [适配器加载实现](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/utils.py#L607-L610)

## 5. 跟着跑一次，再看结果

在 Apple Silicon Mac 上使用 Python 3.12。首次运行时，先激活环境，再按脚本中的说明安装依赖。这里固定 MLX LM 为 `0.32.2`，与脚本的掩码实现对应。 [脚本中的依赖安装说明](./deepseekr1_8b本地微调_mac.py#L18)

```bash
conda activate ai_py312
python -m pip install "mlx-lm[train]==0.32.2" rich
```

在项目根目录运行以下命令。把示例中的两个路径换成你本机的模型目录和数据文件。如果下载模型时使用了 Hugging Face 的默认缓存，模型路径应指向含有 `config.json` 的 `snapshots/<版本号>` 目录。 [Hugging Face 缓存文档](https://huggingface.co/docs/huggingface_hub/en/guides/cli#specify-cache-directory)

```bash
python "01-standard_template/deepseekr1_8b本地微调_mac.py" \
  --model "/实际路径/MLX-4bit模型目录" \
  --data "/实际路径/medical_o1_sft_Chinese.json" \
  --batch-size 1 --steps 1 --output "./DeepSeek-R1-smoke"
```

上面的命令使用默认损失，提示词也参与计分。要试跑只给推理、答案和结束标记计分的模式，在同一命令里加入 `--mask-prompt`，并把输出目录换成 `--output "./DeepSeek-R1-smoke-masked"`，方便保留两次运行的适配器。 [`--mask-prompt` 参数](./deepseekr1_8b本地微调_mac.py#L237)

1. **先确认一次更新跑完。** 单步试跑用于检查模型能加载、数据能处理、适配器能保存。之后去掉 `--steps 1` 就会使用默认的 60 次更新。为这次训练选择单独的 `--output` 目录，便于保留每次实验的结果。
2. **看同一个问题在训练前后的输出。** 加上 `--demo`，脚本会在训练前后各用 `DEMO_QUESTIONS[0]` 生成一次回答，每次最多生成 1200 个词元。可以观察回答结构、推理段落和最终答案的变化。 [训练前推理](./deepseekr1_8b本地微调_mac.py#L285) · [训练后推理](./deepseekr1_8b本地微调_mac.py#L337)
3. **用留出的题目判断训练效果。** 当前脚本的 `--data` 只提供训练样本，训练调用也未传入验证集。要观察对新题的效果，可以固定提示词和生成参数，在留出的题目上比较基座模型和加载适配器后的输出。 [训练调用](./deepseekr1_8b本地微调_mac.py#L208) · [微调效果评测方案](./deepseekr1_8b微调效果评测方案.md)
