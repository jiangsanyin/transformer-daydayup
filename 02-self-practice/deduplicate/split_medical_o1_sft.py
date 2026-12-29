#!/usr/bin/env python3
"""按现有顺序将 17173 条中文医疗问答拆分为训练集、测试集和验证集。

在项目根目录运行
    python 02-self-practice/deduplicate/split_medical_o1_sft.py \
        02-self-practice/deduplicate/medical_o1_sft_Chinese_all.json

输出写到输入文件所在目录。脚本只使用 Python 标准库。
"""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


SPLITS = (("train", 15_000), ("test", 1_000), ("valid", 1_173))


def split_dataset(source_path):
    rows = json.loads(source_path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("输入须为 JSON 数组，且每条样本须为 JSON 对象。")

    expected_count = sum(count for _, count in SPLITS)
    if len(rows) != expected_count:
        raise ValueError(f"输入应有 {expected_count} 条样本，实际有 {len(rows)} 条。")

    outputs = {}
    pending = {}
    start = 0
    for split_name, count in SPLITS:
        destination = source_path.parent / f"medical_o1_sft_Chinese_{count}_{split_name}.json"
        records = rows[start : start + count]
        start += count
        outputs[destination] = count
        if destination.exists() or destination.is_symlink():
            if json.loads(destination.read_text(encoding="utf-8-sig")) != records:
                raise FileExistsError(f"目标文件已存在且内容不同，无法生成 {destination}")
        else:
            pending[destination] = records

    if pending:
        # 先写完临时文件，再发布到目标路径，避免中断留下半截 JSON 或覆盖现有文件。
        with TemporaryDirectory(prefix=".medical-split-", dir=source_path.parent) as temp_dir:
            for destination, records in pending.items():
                temporary_path = Path(temp_dir) / destination.name
                with temporary_path.open("w", encoding="utf-8") as output:
                    json.dump(records, output, ensure_ascii=False, indent=4)
                    output.write("\n")
            for destination in pending:
                os.link(Path(temp_dir) / destination.name, destination)

    return outputs


def main():
    parser = argparse.ArgumentParser(description="按原顺序拆分中文医疗问答数据集。")
    parser.add_argument("source", type=Path, help="包含 17173 条样本的总 JSON 文件")
    args = parser.parse_args()
    try:
        outputs = split_dataset(args.source.expanduser())
    except (OSError, ValueError) as error:
        parser.exit(1, f"拆分失败：{error}\n")
    for destination, count in outputs.items():
        print(f"{destination}（{count} 条）")


if __name__ == "__main__":
    main()
