# step1.py 实现根据新闻标题搜索新闻内容并总结的功能
import argparse
import json
import os
import time
from openai import OpenAI
from opencc import OpenCC

# DashScope 的 OpenAI 兼容端点
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def get_client(api_key=None):
    """初始化并返回 DashScope OpenAI 兼容客户端"""
    resolved_key = api_key or os.getenv("DASHSCOPE_API_KEY", "")
    if not resolved_key:
        raise ValueError(
            "未检测到 DashScope API Key，请设置环境变量 DASHSCOPE_API_KEY 或通过 --api-key 传入。"
        )
    return OpenAI(api_key=resolved_key, base_url=BASE_URL)


def save_json(data, file_path):
    """确保父目录存在并保存 JSON 文件"""
    parent_dir = os.path.dirname(os.path.abspath(file_path))
    os.makedirs(parent_dir, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def news_content_summary(
    input_file,
    output_file,
    model="qwen-max",
    api_key=None,
    max_retries=3,
    retry_delay=2,
    resume=False,
):
    """
    根据新闻标题检索并生成摘要。
    适用于输入文件是 JSON 数组格式：[{...}, {...}, ...]
    """
    client = get_client(api_key)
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

    system_content = """你是一个专业的新闻摘要助手。请将新闻内容总结为200字左右的摘要。
    要求:
    1. 字数控制在180-220字之间
    2. 提取核心信息:何人、何事、何时、何地、为何、如何
    3. 保持客观中立,不添加主观评论
    4. 保留关键数据、时间、人名等重要信息
    5. 按重要性排序,最重要的信息放在开头
    6. 语言简洁流畅,避免冗余
    输出格式:
    直接输出摘要正文,无需标题或分段。"""

    processed_data = []
    total = len(data)

    for idx, item in enumerate(data, 1):
        item_id = item.get("id", "")
        item_type = item.get("word_type", "")
        input_type = item.get("input_type", "")

        if input_type != "新闻标题":
            processed_data.append(item)
            print(f"[{idx}/{total}] {item_id} ({input_type}) -> 跳过摘要生成")
            continue

        # 断点续跑命中且摘要非空，直接复用
        if (
            resume
            and item_id in existing_by_id
            and existing_by_id[item_id].get("news_summary")
        ):
            processed_data.append(existing_by_id[item_id])
            print(f"[{idx}/{total}] {item_id} -> 已有摘要，跳过")
            continue

        headline = item.get("news_headline", "")
        print(f"[{idx}/{total}] {item_id} ({item_type}) -> 正在检索摘要: {headline}")
        prompt = f"搜索新闻“{headline}”，并使用200字左右总结其中的核心内容。"

        api_response = None
        api_success = False
        for attempt in range(max_retries):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_content},
                        {"role": "user", "content": prompt},
                    ],
                    extra_body={"enable_search": True, "enable_thinking": True, "top_k": 40},
                    temperature=0.3,  # 低温度保证稳定性和准确性
                    top_p=0.9,        # 适度的采样范围
                    max_tokens=500,
                )
                api_response = response
                api_success = True
                break
            except Exception as e:
                print(
                    f"  [{item_id}] 第 {attempt + 1}/{max_retries} 次调用失败: {e}"
                )
                if attempt < max_retries - 1:
                    wait_seconds = retry_delay * (attempt + 1)
                    print(f"  等待 {wait_seconds} 秒后重试...")
                    time.sleep(wait_seconds)
                else:
                    print(f"  [{item_id}] 已达到最大重试次数({max_retries})，摘要置空")

        if api_success:
            raw_summary = (api_response.choices[0].message.content or "").strip()
            news_summary = cc.convert(raw_summary) if item_type == "traditional" else raw_summary
            print(f"  [{item_id}] 摘要生成成功 ({len(news_summary)} 字)")
        else:
            news_summary = ""

        new_item = {
            "id": item_id,
            "news_headline": headline,
            "keyword1": item.get("keyword1", ""),
            "keyword2": item.get("keyword2", ""),
            "input_type": input_type,
            "word_type": item_type,
            "news_summary": news_summary,
        }
        processed_data.append(new_item)

        # 增量保存（续跑时保留尚未遍历到的历史记录，防止中途失败截断后续缓存）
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
        description="Step 1: 使用 Qwen-Max 联网搜索对新闻标题进行数据增强（生成新闻摘要）"
    )
    parser.add_argument(
        "--input",
        default=os.path.join(base_dir, "data", "eval.json"),
        help="输入 JSON 文件路径",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(base_dir, "output", "step1.json"),
        help="输出 JSON 文件路径",
    )
    parser.add_argument("--model", default="qwen-max", help="调用的模型名称")
    parser.add_argument("--api-key", default=None, help="DashScope API Key（默认读取 DASHSCOPE_API_KEY）")
    parser.add_argument("--max-retries", type=int, default=3, help="单条最大重试次数")
    parser.add_argument("--retry-delay", type=int, default=2, help="基础重试间隔（秒）")
    parser.add_argument("--resume", action="store_true", help="启用断点续跑，跳过已有摘要的条目")
    args = parser.parse_args()

    news_content_summary(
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
