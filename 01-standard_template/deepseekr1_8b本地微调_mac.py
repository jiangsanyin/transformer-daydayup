#!/usr/bin/env python3
# 本地微调 DeepSeek-R1-Distill-Llama-8B
#
# 功能简介
# 使用 MLX LM 对 DeepSeek R1 8B 进行 LoRA 微调。Apple Silicon Mac 使用 Metal，Linux 可使用 CPU。
# 脚本检查本地模型文件，读取中文医疗问答数据的全部样本，将问题、推理过程和答案
# 拼成训练文本。LoRA 冻结基座权重，只训练新增的低秩适配器。使用 MLX 4-bit 权重时，
# 基座在训练期间保持量化，可降低内存占用。加上 --demo 可以查看微调前后的示例输出。
#
# 运行准备
#   环境   使用 Python 3.12。若使用 Conda，先执行 conda activate ai_py312。
#   模型   --model 指向本地模型目录，目录应包含 config.json、词元化器和 Safetensors 权重。
#          推荐使用 mlx-community/DeepSeek-R1-Distill-Llama-8B-4bit。
#   数据   --data 接受 JSON 数组文件或逐行存储样本的 JSONL 文件。每条记录包含
#          Question（问题）、Complex_CoT（推理过程）和 Response（答案），均为非空字符串。
#          传入目录时，脚本读取其中的 medical_o1_sft_Chinese.json。
#
# 安装 Python 依赖
#   Apple Silicon Mac
#     python -m pip install "mlx-lm[train]==0.32.2" rich
#   Ubuntu 22.04 x86_64（CPU，glibc 2.35）
#     python -m pip install "mlx[cpu]==0.32.2" "mlx-lm[train]==0.32.2" rich
#   MLX LM 会安装 NumPy 和 Transformers；rich 用于显示训练日志和进度。
#   Ubuntu 命令固定 MLX CPU 版本，以使用兼容Ubuntu22.04 LTS上 glibc 2.35 的预编译包。
#
# 使用方法（在项目根目录运行，将两个路径换成本机的实际路径）
#   deepseek_model_dir="$HOME/AI_models/DeepSeek-R1-Distill-Llama-8B-4bit"
#   medical_dataset_file="/实际路径/medical_o1_sft_Chinese.json"
# 如需下载模型，可先运行 hf download mlx-community/DeepSeek-R1-Distill-Llama-8B-4bit --local-dir "$deepseek_model_dir"。
#   python "01-standard_template/deepseekr1_8b本地微调_mac.py" \
#     --model "$deepseek_model_dir" --data "$medical_dataset_file" \
#     --batch-size 1 --steps 1 --output "./DeepSeek-R1-smoke"
# 上面的命令试跑一次优化器更新。正式训练时去掉 --steps 1 和 --output "./DeepSeek-R1-smoke"。
# 默认更新 60 次，最大序列长度为 2048 个词元，输出目录为 ./DeepSeek-R1-Medical-COT。
# --mask-prompt 默认关闭，整段文本参与下一词元损失计算。
# 在命令末尾加 --mask-prompt 时，提示词和问题仍作为输入，损失只计算推理、答案及结束标记。
# 输出包含 adapters.safetensors 和 adapter_config.json，配置中记录 mask_prompt 的设置。
# 加 --demo 查看微调前后的输出。另起进程推理时，加载基座模型和适配器。传入 --help 查看全部参数。

"""使用 MLX LM 对本地 DeepSeek R1 模型进行 LoRA 微调。"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace


# 训练和推理共用这个提示词前缀。训练时在 <think> 后拼接样本的推理和答案，
# 演示时只填入问题，由模型从 <think> 后继续生成。
PROMPT_TEMPLATE = """请用中文回答下面的医疗问题。
先分析题目提供的信息，分步骤说明判断依据，
再给出清晰、准确的最终答案。

### 任务
请从医疗专业角度作答，并根据问题运用临床推理、
诊断或治疗方案制定方面的知识。

### 问题
{question}

### 回答
<think>
"""

# 这些问题仅在 --demo 模式下用于观察输出。
# 第一个问题在训练前后各运行一次，第二个问题只在训练后运行。
DEMO_QUESTIONS = (
    "一名61岁女性，长期在咳嗽或打喷嚏等活动时不自觉排尿，但夜间无漏尿，现接受妇科检查和Q-tip检查。"
    "基于这些发现，膀胱测压最有可能揭示她的残余容量和逼尿肌收缩情况？",
    "59岁男性，发热，寒颤，盗汗，全身疲劳，主动脉瓣上有12毫米的赘生物。"
    "血液培养显示革兰氏阳性，过氧化氢酶阴性，γ-溶血性球菌链，不能在6.5%的NaCl培养基中生长。"
    "这个病人最有可能的诱发因素是什么？",
)

# 每个 Llama Transformer 层内要添加 LoRA 的模块路径。
# 注意力模块包含查询、键、值和输出投影，MLP 模块包含门控、升维和降维投影。
# 训练时冻结基座权重，只更新这些投影上新增的低秩矩阵。
LORA_KEYS = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]


def positive_int(value):
    # argparse 在解析参数时调用此函数，出现非法值时会标出对应的参数。
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("请输入正整数")
    return number


def validate_model(model_dir):
    # 使用轻量的配置和文件检查提前发现路径错误，无需加载模型权重。
    # DeepSeek-R1-Distill-Llama-8B 使用 Llama 架构，model_type 应为 llama。
    config_path = model_dir / "config.json"
    with config_path.open(encoding="utf-8") as source:
        config = json.load(source)
    if config.get("model_type") != "llama":
        raise ValueError(f"需要 DeepSeek-R1-Distill-Llama 的权重目录。请检查 {config_path}")
    # Safetensors 是文件容器，量化方案由配置决定。MLX 可直接读取 MLX 4-bit 权重。
    # bitsandbytes 4-bit 权重采用独立的量化格式，需要相应的加载器。
    quantization = config.get("quantization_config") or {}
    if quantization.get("quant_method") == "bitsandbytes":
        raise ValueError("MLX 无法加载 bitsandbytes 权重。请使用原版 Safetensors 或 MLX 量化版。")
    if not any(path.is_file() for path in model_dir.glob("model*.safetensors")):
        raise ValueError(f"模型目录缺少 model*.safetensors 权重文件：{model_dir}")
    # 分片索引用 weight_map 将张量名映射到文件名。用集合去重后逐个检查，
    # 以便在下载不完整时一次给出所有缺失的分片。
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        with index_path.open(encoding="utf-8") as source:
            index = json.load(source)
        missing = sorted(
            name for name in set(index["weight_map"].values())
            if not (model_dir / name).is_file()
        )
        if missing:
            raise ValueError(f"缺少权重分片：{', '.join(missing)}")


def read_training_data(path, mask_prompt=False):
    # --data 支持直接传入文件。传入目录时，使用数据集发布的中文文件名。
    if path.is_dir():
        path = path / "medical_o1_sft_Chinese.json"
    fields = ("Question", "Complex_CoT", "Response")
    samples = []
    # utf-8-sig 兼容带 BOM 的 UTF-8 文件。JSONL 逐行读取并跳过空行，
    # 普通 JSON 则一次读入样本数组。
    with path.open(encoding="utf-8-sig") as source:
        if path.suffix.lower() == ".jsonl":
            rows = (json.loads(line) for line in source if line.strip())
        else:
            rows = json.load(source)
            if not isinstance(rows, list):
                raise ValueError("JSON 数据集需要是样本数组。")

        # 遍历全部样本。错误信息中的编号从 1 开始，指读取到的样本序号。
        for index, row in enumerate(rows, 1):
            if not isinstance(row, dict) or any(
                not isinstance(row.get(field), str) or not row[field].strip()
                for field in fields
            ):
                raise ValueError(f"第 {index} 条样本需要非空字段 {', '.join(fields)}。")
            # 掩码模式保留前缀和训练目标的分界，默认模式继续使用整段文本。
            prompt = PROMPT_TEMPLATE.format(question=row["Question"])
            completion = f'{row["Complex_CoT"]}\n</think>\n{row["Response"]}'
            if mask_prompt:
                samples.append({"prompt": prompt, "completion": completion})
            else:
                samples.append({"text": prompt + completion})
    return samples


def tokenize_masked_samples(samples, tokenizer, max_seq_length):
    """为每条样本返回完整词元序列和第一个参与损失的目标位置。"""
    dataset = []
    eos_id = tokenizer.eos_token_id
    for index, sample in enumerate(samples, 1):
        # 分开编码，明确开头的上下文和第一个回答词元之间的边界。
        prompt_ids = tokenizer.encode(sample["prompt"])
        if prompt_ids and prompt_ids[-1] == eos_id:
            prompt_ids.pop()
        first_target = len(prompt_ids)
        if first_target >= max_seq_length:
            raise ValueError(
                f"第 {index} 条样本的提示词就占了 {first_target} 个词元，"
                "截断后没有可计分的回答词元。请增大 --max-seq-length。"
            )
        answer_ids = tokenizer.encode(sample["completion"], add_special_tokens=False)
        if answer_ids[-1] != eos_id:
            answer_ids.append(eos_id)
        dataset.append((prompt_ids + answer_ids, first_target))
    return dataset


def train_lora(args, model, dataset):
    # 使用 MLX LM 原有的 LoRA 安装和训练循环，显式传入需要的损失函数。
    import mlx.core as mx
    from mlx.optimizers import AdamW
    from mlx_lm.cli_ui import make_console, print_lora_run_header
    from mlx_lm.tuner.trainer import TrainingArgs, default_loss, train
    from mlx_lm.tuner.utils import build_schedule, linear_to_lora_layers, print_trainable_parameters
    from mlx_lm.utils import save_config

    def masked_loss(model, batch, lengths):
        # MLX LM 0.32.2 使用包含上界的掩码。长度减一才是最后一个真实词元的下标。
        return default_loss(model, batch, lengths - mx.array([0, 1]))

    mx.random.seed(args.seed)
    model.freeze()
    linear_to_lora_layers(model, args.num_layers, args.lora_parameters)
    if mx.distributed.init().rank() == 0:
        print_lora_run_header(make_console(), args)
    print_trainable_parameters(model)

    output_dir = Path(args.adapter_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(vars(args), output_dir / "adapter_config.json")
    optimizer = AdamW(
        learning_rate=build_schedule(args.lr_schedule),
        **args.optimizer_config["adamw"],
    )
    train(
        model=model,
        optimizer=optimizer,
        train_dataset=dataset,
        args=TrainingArgs(
            batch_size=args.batch_size,
            iters=args.iters,
            steps_per_report=args.steps_per_report,
            steps_per_save=args.save_every,
            adapter_file=output_dir / "adapters.safetensors",
            max_seq_length=args.max_seq_length,
            grad_checkpoint=args.grad_checkpoint,
            grad_accumulation_steps=args.grad_accumulation_steps,
        ),
        loss=masked_loss if args.mask_prompt else default_loss,
    )


def main():
    # --model 指向已下载的模型目录，--data 指向本地训练数据。
    # --output 默认相对于运行脚本时的当前目录。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="本地模型权重目录")
    parser.add_argument("--data", type=Path, required=True, help="中文 JSON/JSONL 数据文件或数据集目录")
    parser.add_argument("--output", type=Path, default=Path("DeepSeek-R1-Medical-COT"),
                        help="保存 LoRA 适配器的目录")
    parser.add_argument("--steps", type=positive_int, default=60, help="优化器更新次数")
    parser.add_argument("--batch-size", type=positive_int, default=2, help="每个小批次的样本数")
    parser.add_argument("--max-seq-length", type=positive_int, default=2048, help="最大序列长度")
    parser.add_argument("--mask-prompt", action="store_true", help="跳过提示词和问题的损失，只计分推理和答案")
    parser.add_argument("--demo", action="store_true", help="运行原 Notebook 的训练前后推理示例")
    args = parser.parse_args()

    # 展开 ~ 并解析为绝对路径，便于识别输入和输出是否指向同一个目录。
    # 先检查路径、数据和参数，再初始化 MLX 和载入权重。
    model_dir = args.model.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()
    try:
        validate_model(model_dir)
        samples = read_training_data(args.data.expanduser(), mask_prompt=args.mask_prompt)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    # 语言模型用当前位置的词元预测下一个词元，因此序列最少需要两个词元。
    # 样本数也要足够组成一个完整的小批次。
    if args.max_seq_length < 2:
        parser.error("--max-seq-length 至少为 2。")
    if len(samples) < args.batch_size:
        parser.error(f"数据集至少需要 {args.batch_size} 条样本。")
    if output_dir == model_dir:
        parser.error("输出目录需要与模型权重目录分开。")

    # 延迟导入训练依赖，让 --help 及输入校验可以在不初始化 MLX 后端的情况下运行。
    try:
        import numpy as np
        from mlx_lm import generate
        from mlx_lm.lora import CONFIG_DEFAULTS
        from mlx_lm.tuner.datasets import CacheDataset, TextDataset
        from mlx_lm.utils import load_model
        from transformers import PreTrainedTokenizerFast
    except ImportError as error:
        parser.exit(1, f"无法导入训练依赖。请按脚本顶部的说明安装当前平台的依赖。\n{error}\n")

    # 直接使用 tokenizer.json 中的分词规则，避免 Transformers 5 自动套用
    # LlamaTokenizer 时丢失 DeepSeek 提示词和训练数据里的中文字。
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_dir, local_files_only=True)
    if args.mask_prompt:
        try:
            dataset = tokenize_masked_samples(samples, tokenizer, args.max_seq_length)
        except ValueError as error:
            parser.error(str(error))
    else:
        dataset = CacheDataset(TextDataset(samples, tokenizer))

    print(f"正在加载模型 {model_dir}，训练样本数 {len(samples)}。", flush=True)
    # MLX 按本地配置加载基座。未量化和 MLX 4-bit 基座均由训练器冻结并添加 LoRA。
    model, _ = load_model(model_dir)
    # print(f"查看模型整体结构：{model}", flush=True)
    if args.demo:
        prompt = PROMPT_TEMPLATE.format(question=DEMO_QUESTIONS[0])
        print("*" * 80)
        print("微调前", generate(model, tokenizer, prompt=prompt, max_tokens=1200))
        print("*" * 80)

    # NumPy 用于批次采样。相同的种子也会传给 MLX 训练器，用于 LoRA 初始化。
    seed = 3407
    np.random.seed(seed)
    # 累积四个小批次的梯度后更新一次参数。默认每批两条样本，
    # 每次更新处理八条样本，同时只需在一次前向和反向计算中处理两条。
    grad_accumulation_steps = 4
    # 学习率先预热至 2e-4，再线性衰减。短跑时缩短预热，
    # 例如 --steps 1 会跳过预热，直接以设定的学习率更新。
    warmup_steps = min(5, args.steps - 1)
    learning_rate = 2e-4
    # 用当前脚本的参数覆盖 MLX LM 的默认配置，再转为训练器需要的属性对象。
    training_args = SimpleNamespace(**(CONFIG_DEFAULTS | {
        "model": str(model_dir),
        "data": str(args.data.expanduser().resolve()),
        "train": True,
        "seed": seed,
        "num_layers": -1,  # 为所有 Transformer 层中的指定模块添加 LoRA。
        "batch_size": args.batch_size,
        # MLX 的 iters 以小批次计数，命令行的 --steps 以优化器更新计数。
        "iters": args.steps * grad_accumulation_steps,
        "adapter_path": str(output_dir),
        "mask_prompt": args.mask_prompt,
        # 训练器会按词元数截断过长样本。梯度检查点通过反向时重算部分前向结果，
        # 减少训练中需要保留的激活值，从而降低内存占用。
        "max_seq_length": args.max_seq_length,
        "grad_checkpoint": True,
        "grad_accumulation_steps": grad_accumulation_steps,
        # 日志间隔按小批次数设置，这里对应每十次优化器更新。
        "steps_per_report": 10 * grad_accumulation_steps,
        "learning_rate": learning_rate,
        # AdamW 对 LoRA 的可训练参数应用权重衰减。
        "optimizer": "adamw",
        "optimizer_config": {"adamw": {"weight_decay": 0.01}},
        "lr_schedule": {
            "name": "linear_schedule",
            "arguments": [learning_rate, 0.0, args.steps - warmup_steps],
            "warmup": warmup_steps,
        },
        # rank 是低秩矩阵的内部维度，scale 控制 LoRA 分支输出的倍率。
        # dropout 为 0 表示关闭 LoRA 分支的随机丢弃。
        "lora_parameters": {"rank": 16, "scale": 1.0, "dropout": 0.0, "keys": LORA_KEYS},
    }))
    # 训练器会在输出目录写入 adapters.safetensors 和 adapter_config.json。
    train_lora(training_args, model, dataset)
    print(f"LoRA 适配器已保存到 {output_dir}")

    if args.demo:
        # 训练已更新内存中的模型。切换到推理模式后，直接使用它生成示例结果。
        model.eval()
        prompt = PROMPT_TEMPLATE.format(question=DEMO_QUESTIONS[0])
        print("*" * 80)
        print("微调后", generate(model, tokenizer, prompt=prompt, max_tokens=1200))
        print("*" * 80)


# 直接运行脚本时启动训练。其他模块导入此文件时只加载定义。
if __name__ == "__main__":
    main()
