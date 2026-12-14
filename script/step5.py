# step5.py 多模型内部投票低共识样本的第三方模型（GPT-5.2）匿名外部仲裁
import argparse
import json
import os
import random
import re
import time

from openai import OpenAI


def get_client(api_key=None, base_url=None):
    """初始化并返回 OpenAI 客户端"""
    resolved_key = api_key or os.getenv("OPENAI_API_KEY", "")
    if not resolved_key:
        raise ValueError(
            "未检测到 OpenAI API Key，请设置环境变量 OPENAI_API_KEY 或通过 --api-key 传入。"
        )
    resolved_base_url = base_url or os.getenv("OPENAI_BASE_URL") or None
    if resolved_base_url:
        return OpenAI(api_key=resolved_key, base_url=resolved_base_url)
    return OpenAI(api_key=resolved_key)


def load_json(file_path):
    """加载 JSON 文件"""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, file_path):
    """确保父目录存在并保存 JSON 文件"""
    parent_dir = os.path.dirname(os.path.abspath(file_path))
    os.makedirs(parent_dir, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def parse_json_response(content):
    """
    解析 API 返回的 JSON 内容，兼容 markdown 代码块及前后额外说明文本。
    """
    if not isinstance(content, str) or not content.strip():
        raise ValueError("模型返回内容为空")

    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    cleaned = content.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed

    raise json.JSONDecodeError("无法从返回文本中解析有效JSON对象", content, 0)


def get_max_vote_score(vote_count):
    """获取首轮内部投票的最高票数"""
    if not vote_count:
        return 0
    return max(vote_count.values())


def call_gpt_for_arbitration(
    client,
    item_data,
    input_type,
    item_id,
    model="gpt-5.2",
    rng=None,
    max_retries=3,
    retry_delay=2,
):
    """
    调用第三方模型（默认 GPT-5.2）对候选笑话进行匿名、随机顺序的外部仲裁投票。
    不传入生成模型身份及首轮票数，避免品牌偏置与投票锚定。
    """
    joke_items = list(item_data["jokes"].items())
    (rng or random).shuffle(joke_items)

    jokes_text = ""
    model_mapping = {}
    for idx, (model_name, joke) in enumerate(joke_items, 1):
        model_key = f"model{idx}"
        model_mapping[model_key] = model_name
        jokes_text += f"\n【笑话{idx}（{model_key}）】\n{joke}\n"

    presentation_order = [
        model_mapping[f"model{i}"] for i in range(1, len(model_mapping) + 1)
    ]
    valid_keys = "/".join(model_mapping.keys())
    valid_actual_models = set(model_mapping.values())

    if input_type == "新闻标题":
        prompt = f"""你是一位专业的幽默评审专家，精通中文笑话的鉴赏与评估。请作为独立第三方评委，从以下候选笑话中选出最幽默、最优质的一个。

新闻标题：{item_data.get('news_headline', '')}
新闻摘要：{item_data.get('news_summary', '')}

候选笑话：
{jokes_text}

请从以下七个维度综合评估每条候选笑话：
1. **可理解性**：语义清晰、易于理解。
2. **冒犯性/适当性**：不包含冒犯、歧视、刻板印象或低俗内容。
3. **笑话识别**：明确具备笑话意图与喜剧结构。
4. **趣味性**（核心权重）：幽默程度高，能引发明显笑意。
5. **创意性**：构思巧妙、角度新颖、有出人意料的转折。
6. **相关性**：与新闻标题及内容主题保持合理关联。
7. **流畅性**：语言表达通顺自然，逻辑完整。

请严格以纯 JSON 格式输出，包含以下字段：
{{
  "best_joke": "你选出的最佳笑话编号({valid_keys})",
  "reason": "选择该笑话的评价理由（100-200字）"
}}"""
    else:
        keyword1 = item_data.get("keyword1", "")
        keyword2 = item_data.get("keyword2", "")
        prompt = f"""你是一位专业的幽默评审专家，精通中文笑话的鉴赏与评估。请作为独立第三方评委，从以下候选笑话中选出最幽默、最优质的一个。

关键词1：{keyword1}
关键词2：{keyword2}

候选笑话：
{jokes_text}

请从以下七个维度综合评估每条候选笑话：
1. **可理解性**：语义清晰、易于理解。
2. **冒犯性/适当性**：不包含冒犯、歧视、刻板印象或低俗内容。
3. **笑话识别**：明确具备笑话意图与喜剧结构。
4. **趣味性**（核心权重）：幽默程度高，能引发明显笑意。
5. **创意性**：构思巧妙、角度新颖、有出人意料的转折。
6. **相关性**（重要）：明确包含两个指定关键词“{keyword1}”和“{keyword2}”，且两者结合自然巧妙；缺少任一关键词应大幅降分。
7. **流畅性**：语言表达通顺自然，逻辑完整。

请严格以纯 JSON 格式输出，包含以下字段：
{{
  "best_joke": "你选出的最佳笑话编号({valid_keys})",
  "reason": "选择该笑话的评价理由（100-200字）"
}}"""

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
            )

            content = (response.choices[0].message.content or "").strip()
            result = parse_json_response(content)

            best_key = result.get("best_joke")
            if not isinstance(best_key, str) or not best_key.strip():
                raise ValueError("返回的 JSON 缺少有效的 best_joke 字段")

            mapped_model = model_mapping.get(best_key.strip(), best_key.strip())
            if mapped_model not in valid_actual_models:
                raise ValueError(f"best_joke 字段值非法: {best_key}")

            return {
                "best_model": mapped_model,
                "reason": result.get("reason", ""),
                "presentation_order": presentation_order,
            }

        except Exception as e:
            if attempt < max_retries - 1:
                print(
                    f"  [{item_id}] 外部仲裁失败 (尝试 {attempt + 1}/{max_retries}): {e}"
                )
                time.sleep(retry_delay * (attempt + 1))
            else:
                print(f"  [{item_id}] 外部仲裁失败，已达最大重试次数: {e}")
                return None

    return None


def process_data(
    step1_data,
    step4_data,
    output_path,
    model="gpt-5.2",
    api_key=None,
    base_url=None,
    seed=42,
    max_retries=3,
    retry_delay=2,
    resume=False,
):
    """执行二级外部仲裁：首轮得票 > 50%（>= 3 票）直通，<= 50%（<= 2 票）交第三方模型仲裁"""
    step1_by_id = {item["id"]: item for item in step1_data if "id" in item}
    rng = random.Random(seed) if seed is not None else random.Random()
    client = None  # 仅在真正需要调用外部仲裁时初始化

    existing_by_id = {}
    if resume and os.path.exists(output_path):
        existing_data = load_json(output_path)
        for existing_item in existing_data:
            item_id = existing_item.get("id", "")
            if item_id:
                existing_by_id[item_id] = existing_item
        print(f"已启用断点续跑，从 {output_path} 加载 {len(existing_by_id)} 条历史记录")

    results = []
    total = len(step4_data)

    for idx, step4_item in enumerate(step4_data, 1):
        item_id = step4_item["id"]
        step1_item = step1_by_id.get(item_id)
        if not step1_item:
            print(f"[{idx}/{total}] 警告: ID {item_id} 在 step1.json 中未找到，跳过")
            continue

        max_score = get_max_vote_score(step4_item.get("vote_count", {}))
        provisional_best_model = step4_item.get("final_best_joke", "")
        jokes = step4_item.get("jokes", {})

        # 断点续跑：首轮直通或已成功完成 GPT 仲裁的条目直接复用
        if resume and item_id in existing_by_id:
            cached = existing_by_id[item_id]
            if max_score >= 3 or (
                cached.get("used_gpt_arbitration") and cached.get("final_best_joke")
            ):
                results.append(cached)
                print(f"[{idx}/{total}] {item_id} -> 已有最终结果，跳过")
                continue

        result_item = {
            "id": item_id,
            "input_type": step4_item.get("input_type", ""),
            "word_type": step1_item.get("word_type", ""),
            "news_headline": step1_item.get("news_headline", ""),
            "keyword1": step1_item.get("keyword1", ""),
            "keyword2": step1_item.get("keyword2", ""),
            "jokes": jokes,
            "vote_count": step4_item.get("vote_count", {}),
            "used_gpt_arbitration": False,
            "final_best_joke_model": provisional_best_model,
            "final_best_joke": "",
            "gpt_reason": "",
        }

        # 超过 50% 票数（4 票制下 >= 3 票）直接采用，否则进入第三方外部仲裁
        if max_score >= 3:
            result_item["final_best_joke"] = jokes.get(provisional_best_model, "")
            print(
                f"[{idx}/{total}] {item_id}: 首轮最高 {max_score} 票，直接采用 {provisional_best_model}"
            )
        else:
            print(
                f"[{idx}/{total}] {item_id}: 首轮最高 {max_score} 票（≤50%），调用 {model} 外部仲裁..."
            )
            if client is None:
                client = get_client(api_key=api_key, base_url=base_url)

            gpt_input = {"jokes": jokes}
            if step4_item.get("input_type") == "新闻标题":
                gpt_input["news_headline"] = step1_item.get("news_headline", "")
                gpt_input["news_summary"] = step1_item.get("news_summary", "")
            else:
                gpt_input["keyword1"] = step1_item.get("keyword1", "")
                gpt_input["keyword2"] = step1_item.get("keyword2", "")

            gpt_result = call_gpt_for_arbitration(
                client=client,
                item_data=gpt_input,
                input_type=step4_item.get("input_type", ""),
                item_id=item_id,
                model=model,
                rng=rng,
                max_retries=max_retries,
                retry_delay=retry_delay,
            )

            if gpt_result:
                chosen_model = gpt_result["best_model"]
                result_item["used_gpt_arbitration"] = True
                result_item["final_best_joke_model"] = chosen_model
                result_item["final_best_joke"] = jokes.get(chosen_model, "")
                result_item["gpt_reason"] = gpt_result.get("reason", "")
                result_item["arbitration_presentation_order"] = gpt_result[
                    "presentation_order"
                ]
                print(f"  外部仲裁完成，选定模型: {chosen_model}")
            else:
                result_item["final_best_joke"] = jokes.get(provisional_best_model, "")
                print(f"  外部仲裁失败，回退采用首轮暂定最优: {provisional_best_model}")

        results.append(result_item)
        if existing_by_id:
            processed_ids = {entry.get("id", "") for entry in results}
            checkpoint = results + [
                v for k, v in existing_by_id.items() if k not in processed_ids
            ]
            save_json(checkpoint, output_path)
        else:
            save_json(results, output_path)

    save_json(results, output_path)
    return results


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(
        description="Step 5: 低共识候选集（<= 50% 票）的第三方模型匿名外部仲裁"
    )
    parser.add_argument(
        "--step1",
        default=os.path.join(base_dir, "output", "step1.json"),
        help="step1 输出 JSON 文件路径（提供新闻摘要与繁简标记）",
    )
    parser.add_argument(
        "--step4",
        default=os.path.join(base_dir, "output", "step4_evaluation_results.json"),
        help="step4 内部投票结果 JSON 文件路径",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(base_dir, "output", "step5_final_results.json"),
        help="输出最终选择结果 JSON 文件路径",
    )
    parser.add_argument("--model", default="gpt-5.2", help="外部仲裁模型名称")
    parser.add_argument(
        "--api-key", default=None, help="OpenAI API Key（默认读取 OPENAI_API_KEY）"
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="可选自定义 OpenAI 兼容接口地址（默认使用官方端点）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="候选笑话随机打乱的随机种子（保证结果可复现）",
    )
    parser.add_argument("--max-retries", type=int, default=3, help="单条最大重试次数")
    parser.add_argument("--retry-delay", type=int, default=2, help="基础重试间隔（秒）")
    parser.add_argument(
        "--resume", action="store_true", help="启用断点续跑，跳过已有最终结果的条目"
    )
    args = parser.parse_args()

    print(f"读取 step1.json: {args.step1}")
    step1_data = load_json(args.step1)
    print(f"读取 step4_evaluation_results.json: {args.step4}")
    step4_data = load_json(args.step4)
    print(f"\n共有 {len(step4_data)} 条数据需要处理\n")

    results = process_data(
        step1_data=step1_data,
        step4_data=step4_data,
        output_path=args.output,
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        seed=args.seed,
        max_retries=args.max_retries,
        retry_delay=args.retry_delay,
        resume=args.resume,
    )

    arbitrated_count = sum(1 for item in results if item.get("used_gpt_arbitration"))
    direct_count = sum(
        1 for item in results if get_max_vote_score(item.get("vote_count", {})) >= 3
    )
    fallback_count = len(results) - arbitrated_count - direct_count

    print(f"\n处理完成！结果已保存到: {args.output}")
    print(f"总计: {len(results)} 条")
    print(f"首轮投票直通 (>=3票): {direct_count} 条")
    print(f"GPT 外部仲裁成功 (<=2票): {arbitrated_count} 条")
    if fallback_count > 0:
        print(f"外部仲裁失败回退: {fallback_count} 条")


if __name__ == "__main__":
    main()
