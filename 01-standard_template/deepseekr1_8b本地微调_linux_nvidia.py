#!/usr/bin/env python3
# 本地微调 DeepSeek-R1-Distill-Llama-8B
#
# 功能简介
# 在 Linux 的单张 NVIDIA GPU 上，用 PyTorch、PEFT 和 Unsloth 对 DeepSeek R1 8B
# 进行 4-bit LoRA 微调。脚本把中文医疗问答中的问题、推理过程和最终答案拼成训练样本。
# 基座权重保持冻结，训练更新的是各 Transformer 块中指定投影上的 LoRA 矩阵。
#
# 运行准备
#   硬件   本脚本的微调需要 PyTorch 可以访问的 NVIDIA GPU，以及可用的 CUDA 驱动。
#          没有 NVIDIA GPU 的 Linux 服务器无法用本脚本执行微调。脚本在加载模型前检查
#          PyTorch 是否为 CUDA 版本和 GPU 是否可用，检查失败就退出。当前没有 CPU 训练路径。
#   环境   使用 Python 3.12。Ubuntu 20.04 LTS + NVIDIA A40 可使用已有的 py31213 环境。
#   模型   --model 指向本地目录，目录应包含 config.json、词元化器和完整的 Safetensors 权重。
#          可使用原始 Transformers 权重或预量化的 bitsandbytes 4-bit 权重。
#   数据   --data 接受 JSON 数组或 JSONL 文件。每条样本需要三个非空字符串字段
#          Question（问题）、Complex_CoT（推理过程）和 Response（答案）。
#          传入目录时，脚本读取其中的 medical_o1_sft_Chinese.json。
#
# 安装 Python 依赖
#   激活 py31213 后，按同目录 deepseekr1_8b本地微调_linux_nvidia.md 的第 2.1 节安装依赖。
#   A40 使用的版本组合包括 PyTorch 2.6.0/CUDA 12.4、Unsloth 2025.2.5、
#   Transformers 4.48.3 和 TRL 0.14.0。该节列出了 PEFT、bitsandbytes 等配套依赖。
#
# 使用方法
#   在脚本所在目录运行，将模型和数据路径替换为服务器上的实际路径。
#   conda activate py31213
#   deepseek_model_dir="$HOME/AI_models/DeepSeek-R1-Distill-Llama-8B-bnb-4bit"
#   medical_dataset_file="/实际路径/medical_o1_sft_Chinese_15000_train.json"
#   python "deepseekr1_8b本地微调_linux_nvidia.py" \
#     --model "$deepseek_model_dir" --data "$medical_dataset_file" \
#     --batch-size 1 --steps 1 --mask-prompt --output "./DeepSeek-R1-A40-smoke"
#
# 上面的命令试跑一次优化器更新。默认每个小批次有 2 条样本，累计 4 个小批次更新一次，
# 一共更新 60 次，最大序列长度为 2048 个词元。--mask-prompt 默认关闭，开启后只对推理、
# 答案和保留下来的结束标记计算损失，提示词和问题仍作为模型输入。
# 默认输出目录为 ./DeepSeek-R1-Medical-COT-linux-nvidia，保存 adapter_model.safetensors、
# adapter_config.json 和词元化器文件。--demo 用同一个问题展示微调前后的回答。
# 传入 --help 可查看全部命令行参数。

"""在 Linux 单卡 NVIDIA GPU 上，用 PyTorch、PEFT 和 Unsloth 微调 DeepSeek R1 8B。

先按同目录 Markdown 安装 CUDA 版 PyTorch 和配套依赖。--model 指向本地的
Transformers Safetensors 模型目录，可使用原始权重或 bitsandbytes 4-bit 权重。
--data 指向含 Question、Complex_CoT 和 Response 的中文 JSON/JSONL 文件。
首次运行可用 --batch-size 1 --steps 1 --mask-prompt，并指定单独的 --output。
"""

import argparse
import json
from pathlib import Path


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

DEMO_QUESTION = (
    "一名61岁女性，长期在咳嗽或打喷嚏等活动时不自觉排尿，但夜间无漏尿，现接受妇科检查和Q-tip检查。"
    "基于这些发现，膀胱测压最有可能揭示她的残余容量和逼尿肌收缩情况？"
)

# PEFT 按模块名匹配，各个 Transformer 块中的同名投影都会加上 LoRA。
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SEED = 3407
GRAD_ACCUMULATION_STEPS = 4
IGNORE_LABEL = -100


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("请输入正整数")
    return number


def validate_model(model_dir):
    config_path = model_dir / "config.json"
    with config_path.open(encoding="utf-8") as source:
        config = json.load(source)
    if config.get("model_type") != "llama":
        raise ValueError(f"需要 DeepSeek-R1-Distill-Llama 的模型目录。请检查 {config_path}")
    quantization = config.get("quantization_config") or {}
    if config.get("quantization") or (
        quantization
        and (
            quantization.get("quant_method") != "bitsandbytes"
            or not quantization.get("load_in_4bit", quantization.get("_load_in_4bit", False))
        )
    ):
        raise ValueError("请使用原始 Transformers Safetensors 或 bitsandbytes 4-bit 权重。")
    if not any(path.is_file() for path in model_dir.glob("model*.safetensors")):
        raise ValueError(f"模型目录缺少 model*.safetensors 权重文件：{model_dir}")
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


def read_training_data(path):
    """读取完整数据文件并检查训练所需的三个字段。"""
    if path.is_dir():
        path = path / "medical_o1_sft_Chinese.json"
    fields = ("Question", "Complex_CoT", "Response")
    samples = []
    with path.open(encoding="utf-8-sig") as source:
        if path.suffix.lower() == ".jsonl":
            rows = (json.loads(line) for line in source if line.strip())
        else:
            rows = json.load(source)
            if not isinstance(rows, list):
                raise ValueError("JSON 数据集需要是样本数组。")
        for index, row in enumerate(rows, 1):
            if not isinstance(row, dict) or any(
                not isinstance(row.get(field), str) or not row[field].strip()
                for field in fields
            ):
                raise ValueError(f"第 {index} 条样本需要非空字段 {', '.join(fields)}。")
            prompt = PROMPT_TEMPLATE.format(question=row["Question"])
            completion = f'{row["Complex_CoT"]}\n</think>\n{row["Response"]}'
            samples.append((prompt, completion))
    return samples


def encode_training_data(samples, tokenizer, max_seq_length, mask_prompt):
    """生成 Trainer 使用的 input_ids 和 labels。模型内部会错开一位计算损失。"""
    dataset = []
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("模型的词元化器缺少 EOS 词元。")

    for index, (prompt, completion) in enumerate(samples, 1):
        prompt_length = 0
        if mask_prompt:
            # 分开编码，保留第一个回答词元的位置，并避免在提示词与回答之间插入 EOS。
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
            if prompt_ids and prompt_ids[-1] == eos_id:
                prompt_ids.pop()
            prompt_length = len(prompt_ids)
            if prompt_length >= max_seq_length:
                raise ValueError(
                    f"第 {index} 条样本的提示词占了 {prompt_length} 个词元，"
                    "截断后没有可计分的回答词元。请增大 --max-seq-length。"
                )
            completion_ids = tokenizer.encode(completion, add_special_tokens=False)
            input_ids = prompt_ids + completion_ids
        else:
            input_ids = tokenizer.encode(prompt + completion, add_special_tokens=True)

        if not input_ids or input_ids[-1] != eos_id:
            input_ids.append(eos_id)
        input_ids = input_ids[:max_seq_length]
        if len(input_ids) < 2:
            raise ValueError(f"第 {index} 条样本编码后不足两个词元。")
        labels = [IGNORE_LABEL] * prompt_length + input_ids[prompt_length:]
        dataset.append({"input_ids": input_ids, "labels": labels})
    return dataset


def show_demo(model, tokenizer, title, max_seq_length):
    import torch
    from unsloth import FastLanguageModel

    prompt = PROMPT_TEMPLATE.format(question=DEMO_QUESTION)
    inputs = tokenizer(prompt, return_tensors="pt")
    prompt_length = inputs["input_ids"].shape[-1]
    max_new_tokens = min(1200, max_seq_length - prompt_length)
    if max_new_tokens < 1:
        print(f"{title}演示跳过，演示提示词占 {prompt_length} 个词元，请增大 --max-seq-length。")
        return
    FastLanguageModel.for_inference(model)
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs.to(model.device),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    answer = tokenizer.decode(output_ids[0, prompt_length:], skip_special_tokens=True)
    print(f"\n{title}\n{answer}\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="本地 Transformers 模型目录")
    parser.add_argument("--data", type=Path, required=True, help="中文 JSON/JSONL 训练文件或数据目录")
    parser.add_argument("--output", type=Path, default=Path("DeepSeek-R1-Medical-COT-linux-nvidia"),
                        help="保存 LoRA 适配器和训练检查点的目录")
    parser.add_argument("--steps", type=positive_int, default=60, help="优化器更新次数")
    parser.add_argument("--batch-size", type=positive_int, default=2, help="每个小批次的样本数")
    parser.add_argument("--max-seq-length", type=positive_int, default=2048, help="训练序列的最大词元数")
    parser.add_argument("--mask-prompt", action="store_true", help="只对推理、答案和结束词元计分")
    parser.add_argument("--demo", action="store_true", help="用同一个问题展示训练前后的输出")
    args = parser.parse_args()

    model_dir = args.model.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()
    if args.max_seq_length < 2:
        parser.error("--max-seq-length 至少为 2。")
    if model_dir == output_dir:
        parser.error("输出目录需要与基座权重目录分开。")
    try:
        validate_model(model_dir)
        samples = read_training_data(args.data.expanduser())
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if len(samples) < args.batch_size:
        parser.error(f"数据集至少需要 {args.batch_size} 条样本。")

    try:
        import torch
    except ImportError as error:
        parser.exit(1, f"无法导入 PyTorch，请按同目录 Markdown 安装 CUDA 版依赖。\n{error}\n")
    if not torch.cuda.is_available() or torch.version.cuda is None:
        parser.exit(1, "当前 PyTorch 不能访问 NVIDIA GPU。请检查 nvidia-smi 和 CUDA 版 PyTorch。\n")

    # Unsloth 要先于 Transformers 和 PEFT 导入，以便应用它的训练补丁。
    try:
        from unsloth import FastLanguageModel
        from datasets import Dataset
        from peft import PeftModel
        from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments
    except ImportError as error:
        parser.exit(1, f"无法导入训练依赖，请检查同目录 Markdown 中的版本组合。\n{error}\n")

    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"GPU：{torch.cuda.get_device_name(0)}，计算精度：{dtype}，训练样本数：{len(samples)}。", flush=True)
    print(f"正在加载本地基座权重：{model_dir}", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(model_dir),
        max_seq_length=args.max_seq_length,
        dtype=dtype,
        load_in_4bit=True,
        device_map={"": 0},
        trust_remote_code=False,
        local_files_only=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.demo:
        show_demo(model, tokenizer, "微调前", args.max_seq_length)
        FastLanguageModel.for_training(model)

    print("正在编码训练样本。", flush=True)
    try:
        dataset = Dataset.from_list(
            encode_training_data(samples, tokenizer, args.max_seq_length, args.mask_prompt)
        )
    except ValueError as error:
        parser.error(str(error))
    del samples
    tokenizer.padding_side = "right"

    # Unsloth 用 PEFT 安装 LoRA。标准 LoRA 的缩放系数为 lora_alpha / r，即 16 / 16。
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=LORA_TARGETS,
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
        use_rslora=False,
        loftq_config=None,
    )
    if not isinstance(model, PeftModel):
        raise RuntimeError("Unsloth 未返回 PEFT 模型，无法按 LoRA 适配器格式保存。")
    model.print_trainable_parameters()

    # Collator 对齐不同长度的样本，生成 attention_mask，并用 -100 填充 labels。
    # 提示词标签和补齐位置上的 -100 都会被因果语言模型的交叉熵忽略。
    collator = DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=IGNORE_LABEL)
    trainer = Trainer(
        model=model,
        train_dataset=dataset,
        processing_class=tokenizer,
        data_collator=collator,
        args=TrainingArguments(
            output_dir=str(output_dir),
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=GRAD_ACCUMULATION_STEPS,
            max_steps=args.steps,
            warmup_steps=min(5, args.steps - 1),
            learning_rate=2e-4,
            lr_scheduler_type="linear",
            optim="adamw_8bit",
            weight_decay=0.01,
            bf16=use_bf16,
            fp16=not use_bf16,
            seed=SEED,
            data_seed=SEED,
            dataloader_drop_last=True,
            remove_unused_columns=False,
            logging_first_step=True,
            logging_steps=10,
            save_strategy="steps",
            save_steps=25,
            save_safetensors=True,
            report_to="none",
        ),
    )
    trainer.train()

    # PEFT 保存 LoRA 权重和配置。另存词元化器，便于之后使用同一套分词规则。
    model.save_pretrained(str(output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(output_dir))
    print(f"LoRA 适配器已保存到 {output_dir}", flush=True)
    if args.demo:
        show_demo(model, tokenizer, "微调后", args.max_seq_length)


if __name__ == "__main__":
    main()
