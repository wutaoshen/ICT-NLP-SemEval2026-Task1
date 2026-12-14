# step2.py 从新闻标题以及新闻内容中提取关键词并进行联想
import argparse
import json
import os
import re
import time
from typing import Any, Dict

import dashscope
from dashscope import Generation
from opencc import OpenCC


def configure_dashscope(api_key=None):
    """配置并校验 DashScope API Key"""
    resolved_key = api_key or os.getenv("DASHSCOPE_API_KEY", "")
    if not resolved_key:
        raise ValueError(
            "未检测到 DashScope API Key，请设置环境变量 DASHSCOPE_API_KEY 或通过 --api-key 传入。"
        )
    dashscope.api_key = resolved_key


def save_json(data, file_path):
    """确保父目录存在并保存 JSON 文件"""
    parent_dir = os.path.dirname(os.path.abspath(file_path))
    os.makedirs(parent_dir, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def parse_json_response(content: str) -> Dict[str, Any]:
    """解析 API 返回的 JSON 内容，兼容 markdown 代码块包裹"""
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        cleaned = content.strip()
        cleaned = re.sub(r"^```json\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        return json.loads(cleaned)


def _is_valid_associations(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 3
        and all(isinstance(w, str) and w.strip() for w in value)
    )


def extract_humor_keywords(
    sentence1: str,
    sentence2: str,
    model: str = "qwen-max",
    max_retries: int = 3,
    retry_delay: int = 2,
) -> Dict[str, Any]:
    """从新闻标题与新闻摘要中各提取一个关键词，并分别生成 3 个联想词"""
    fallback = {
        "sentence1_keyword": sentence1.split()[0] if sentence1 else "默认词1",
        "sentence2_keyword": sentence2.split()[0] if sentence2 else "默认词2",
        "associations1": ["意外转折", "夸张变形", "身份错位"],
        "associations2": ["逻辑反转", "时代错位", "动物拟人"],
    }

    prompt = f"""
    你是一个专业喜剧编剧，擅长从新闻中发现幽默潜质。请严格按以下步骤操作：
    
    1. 从新闻标题中提取【一个】独特/荒诞/有双关潜力的关键词
       - 避免普通名词（如"人"、"东西"）
       - 优先选择：反常识组合、拟人化对象、意外属性、文化梗
       - 新闻标题：「{sentence1}」
    
    2. 从新闻内容总结中提取【一个】与第一个词不同但同样独特/荒诞/有双关潜力的关键词
       - 要求与第一个词形成反差（如：严肃vs幼稚、科技vs原始）
       - 新闻内容总结：「{sentence2}」
    
    3. 为每个关键词进行联想（各3个）：
       - 联想词应与关键词相关，但更具创意和幽默潜力
       - 例：关键词"咖啡" → ["茶", "打工人", "熬夜"]

    4. 【严格遵守】输出必须是纯JSON，包含以下字段：
       {{
         "sentence1_keyword": "字符串",
         "sentence2_keyword": "字符串",
         "associations1": ["字符串1", "字符串2", "字符串3"],
         "associations2": ["字符串1", "字符串2", "字符串3"]
       }}
    """

    required_keys = [
        "sentence1_keyword",
        "sentence2_keyword",
        "associations1",
        "associations2",
    ]

    for attempt in range(max_retries):
        try:
            response = Generation.call(
                model=model,
                prompt=prompt,
                response_format={"type": "json_object"},  # 强制 JSON 格式
                temperature=0.85,  # 增加创意性
                top_p=0.9,
            )

            if response.status_code != 200:
                raise RuntimeError(f"API请求失败: {response.code} - {response.message}")

            result = parse_json_response(response.output.text)

            if not all(key in result for key in required_keys):
                raise ValueError("响应缺少必要字段")

            if not (
                isinstance(result["sentence1_keyword"], str)
                and isinstance(result["sentence2_keyword"], str)
                and _is_valid_associations(result["associations1"])
                and _is_valid_associations(result["associations2"])
            ):
                raise ValueError("关键词或联想词格式/数量不符合要求")

            return result

        except Exception as e:
            print(f"  提取关键词失败 (尝试 {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(retry_delay * (attempt + 1))

    print("  已达最大重试次数，使用备用关键词方案")
    return fallback


def keywords_associations(
    keyword1: str,
    keyword2: str,
    model: str = "qwen-max",
    max_retries: int = 3,
    retry_delay: int = 2,
) -> Dict[str, Any]:
    """为给定的两个关键词各生成 3 个联想词"""
    fallback = {
        "keyword1": keyword1,
        "keyword2": keyword2,
        "associations1": ["意外转折", "夸张变形", "身份错位"],
        "associations2": ["逻辑反转", "时代错位", "动物拟人"],
    }

    prompt = f"""
    你是一个专业喜剧编剧，擅长从词语中发现幽默潜质并进行联想。请严格按以下步骤操作：
    
    1. 为每个关键词进行联想（各3个）：
       - 联想词应与关键词相关，但更具创意和幽默潜力
       - 例：关键词"咖啡" → ["茶", "打工人", "熬夜"]
       - 关键词1：「{keyword1}」
       - 关键词2：「{keyword2}」

    2. 【严格遵守】输出必须是纯JSON，包含以下字段：
       {{
         "keyword1": "字符串",
         "keyword2": "字符串",
         "associations1": ["字符串1", "字符串2", "字符串3"],
         "associations2": ["字符串1", "字符串2", "字符串3"]
       }}
    """

    required_keys = ["keyword1", "keyword2", "associations1", "associations2"]

    for attempt in range(max_retries):
        try:
            response = Generation.call(
                model=model,
                prompt=prompt,
                response_format={"type": "json_object"},  # 强制 JSON 格式
                temperature=0.85,  # 增加创意性
                top_p=0.9,
            )

            if response.status_code != 200:
                raise RuntimeError(f"API请求失败: {response.code} - {response.message}")

            result = parse_json_response(response.output.text)

            if not all(key in result for key in required_keys):
                raise ValueError("响应缺少必要字段")

            if not (
                _is_valid_associations(result["associations1"])
                and _is_valid_associations(result["associations2"])
            ):
                raise ValueError("联想词格式/数量不符合要求")

            return result

        except Exception as e:
            print(f"  关键词联想失败 (尝试 {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(retry_delay * (attempt + 1))

    print("  已达最大重试次数，使用备用联想词方案")
    return fallback


def news_keywords(
    input_file: str,
    output_file: str,
    model: str = "qwen-max",
    api_key=None,
    max_retries: int = 3,
    retry_delay: int = 2,
    resume: bool = False,
):
    """
    统一处理新闻标题与关键词对，生成双源关键词与联想词集合。
    适用于输入文件是 JSON 数组格式：[{...}, {...}, ...]
    """
    configure_dashscope(api_key)
    cc = OpenCC("s2tw")  # 简体到繁体中文转换

    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 断点续跑：加载已有输出中已成功处理的条目
    existing_by_id = {}
    if resume and os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as f:
            existing_data = json.load(f)
        for existing_item in existing_data:
            item_id = existing_item.get("id", "")
            if item_id:
                existing_by_id[item_id] = existing_item
        print(f"已启用断点续跑，从 {output_file} 加载 {len(existing_by_id)} 条历史记录")

    processed_data = []
    total = len(data)

    for idx, item in enumerate(data, 1):
        item_id = item.get("id", "")
        input_type = item.get("input_type", "")
        word_type = item.get("word_type", "")

        if (
            resume
            and item_id in existing_by_id
            and _is_valid_associations(existing_by_id[item_id].get("keyword1_associations"))
            and _is_valid_associations(existing_by_id[item_id].get("keyword2_associations"))
        ):
            processed_data.append(existing_by_id[item_id])
            print(f"[{idx}/{total}] {item_id} -> 已有关键词联想，跳过")
            continue

        print(f"[{idx}/{total}] {item_id} ({input_type}, {word_type}) -> 处理中...")

        if input_type == "新闻标题":
            headline = item.get("news_headline", "") or ""
            summary = item.get("news_summary", "") or ""
            humor_data = extract_humor_keywords(
                headline,
                summary,
                model=model,
                max_retries=max_retries,
                retry_delay=retry_delay,
            )
            kw1 = humor_data["sentence1_keyword"]
            kw2 = humor_data["sentence2_keyword"]
            assoc1 = humor_data["associations1"]
            assoc2 = humor_data["associations2"]

            if word_type == "traditional":
                kw1 = cc.convert(kw1)
                kw2 = cc.convert(kw2)
                assoc1 = [cc.convert(word) for word in assoc1]
                assoc2 = [cc.convert(word) for word in assoc2]

            new_item = {
                "id": item_id,
                "news_headline": headline,
                "keyword1": kw1,
                "keyword2": kw2,
                "input_type": input_type,
                "word_type": word_type,
                "news_summary": summary,
                "keyword1_associations": assoc1,
                "keyword2_associations": assoc2,
            }
        else:
            orig_kw1 = item.get("keyword1", "") or ""
            orig_kw2 = item.get("keyword2", "") or ""
            humor_data = keywords_associations(
                orig_kw1,
                orig_kw2,
                model=model,
                max_retries=max_retries,
                retry_delay=retry_delay,
            )
            assoc1 = humor_data["associations1"]
            assoc2 = humor_data["associations2"]

            if word_type == "traditional":
                assoc1 = [cc.convert(word) for word in assoc1]
                assoc2 = [cc.convert(word) for word in assoc2]

            # 关键词分支保留题目原始关键词，避免被模型输出改写
            new_item = {
                "id": item_id,
                "news_headline": item.get("news_headline", ""),
                "keyword1": orig_kw1,
                "keyword2": orig_kw2,
                "input_type": input_type,
                "word_type": word_type,
                "keyword1_associations": assoc1,
                "keyword2_associations": assoc2,
            }

        print(
            f"  [{item_id}] 关键词: ({new_item['keyword1']}, {new_item['keyword2']}) "
            f"| 联想1: {new_item['keyword1_associations']} "
            f"| 联想2: {new_item['keyword2_associations']}"
        )
        processed_data.append(new_item)
        if existing_by_id:
            processed_ids = {entry.get("id", "") for entry in processed_data}
            checkpoint = processed_data + [
                v for k, v in existing_by_id.items() if k not in processed_ids
            ]
            save_json(checkpoint, output_file)
        else:
            save_json(processed_data, output_file)

    save_json(processed_data, output_file)
    print(f"成功处理 {len(processed_data)} 条数据，结果已保存到: {output_file}")


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(
        description="Step 2: 双源语义线索提取与关键词联想（统一新闻标题与关键词对生成模式）"
    )
    parser.add_argument(
        "--input",
        default=os.path.join(base_dir, "output", "step1.json"),
        help="输入 JSON 文件路径",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(base_dir, "output", "step2.json"),
        help="输出 JSON 文件路径",
    )
    parser.add_argument("--model", default="qwen-max", help="调用的模型名称")
    parser.add_argument(
        "--api-key", default=None, help="DashScope API Key（默认读取 DASHSCOPE_API_KEY）"
    )
    parser.add_argument("--max-retries", type=int, default=3, help="单条最大重试次数")
    parser.add_argument("--retry-delay", type=int, default=2, help="基础重试间隔（秒）")
    parser.add_argument(
        "--resume", action="store_true", help="启用断点续跑，跳过已有联想结果的条目"
    )
    args = parser.parse_args()

    news_keywords(
        input_file=args.input,
        output_file=args.output,
        model=args.model,
        api_key=args.api_key,
        max_retries=args.max_retries,
        retry_delay=args.retry_delay,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
