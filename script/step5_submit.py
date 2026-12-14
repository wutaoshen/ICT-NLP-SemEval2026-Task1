# step5_submit.py 将最终选出的笑话导出为 SemEval 竞赛提交格式（TSV）
import argparse
import csv
import json
import os
import re

from opencc import OpenCC


def load_json(file_path):
    """加载 JSON 文件"""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_tsv(data, file_path):
    """确保父目录存在并保存为 TSV 文件"""
    parent_dir = os.path.dirname(os.path.abspath(file_path))
    os.makedirs(parent_dir, exist_ok=True)
    with open(file_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["id", "text"])
        for item in data:
            writer.writerow([item["id"], item["text"]])


def remove_format_chars(text):
    """删除文本中的换行符、回车符、制表符等格式符号"""
    if not text:
        return text
    text = text.replace("\n", "").replace("\r", "").replace("\t", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_id_and_joke(step5_data):
    """提取 id 和 final_best_joke，并按 word_type 处理繁体转换"""
    cc = OpenCC("s2t")  # Simplified to Traditional
    results = []
    for item in step5_data:
        text = remove_format_chars(item.get("final_best_joke", ""))
        if item.get("word_type", "") == "traditional" and text:
            text = cc.convert(text)
        results.append({"id": item.get("id", ""), "text": text})
    return results


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(
        description="将 step5_final_results.json 导出为 SemEval-2026 Task 1 提交 TSV"
    )
    parser.add_argument(
        "--input",
        default=os.path.join(base_dir, "output", "step5_final_results.json"),
        help="step5 最终结果 JSON 文件路径",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(base_dir, "output", "step5_submit.tsv"),
        help="输出提交 TSV 文件路径",
    )
    args = parser.parse_args()

    print(f"读取 step5_final_results.json: {args.input}")
    step5_data = load_json(args.input)
    print(f"共有 {len(step5_data)} 条数据")

    results = extract_id_and_joke(step5_data)

    print(f"保存 TSV 文件到: {args.output}")
    save_tsv(results, args.output)
    print(f"\n处理完成！已提取 {len(results)} 条数据，输出文件: {args.output}")


if __name__ == "__main__":
    main()
