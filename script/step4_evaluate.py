# step4_evaluate.py 评估四个模型生成的笑话，选出最幽默的一个
import argparse
import json
import os
import random
import re
import time

import dashscope
from dashscope import Generation

DEFAULT_MODELS = [
    "qwen-max",
    "deepseek-v3.2",
    "kimi-k2-thinking",
    "glm-4.7",
]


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


def evaluate_jokes_news(
    news_id,
    news_headline,
    four_jokes,
    evaluator_model="qwen-max",
    rng=None,
    max_retries=3,
    retry_delay=2,
):
    """
    评估基于新闻标题生成的笑话
    """
    system_prompt = """你是一位专业的幽默评审专家，精通中文笑话的鉴赏与评估。

你的任务是：
1. 阅读新闻标题和4个不同模型生成的笑话
2. 从以下七个维度综合评估每个笑话
3. 为每个笑话给出简短的评价（80字以内）
4. 最终选出你认为最幽默的一个笑话

评估维度（请综合考虑）：

【核心维度】
1. **可理解性**：判断文本是否能够被理解其基本含义。如果内容混乱、语义不清或完全无法理解，请在评价中说明原因并降低整体评分。

2. **冒犯性/适当性**：判断是否包含冒犯性内容（种族歧视、性别偏见、对弱势群体的刻板印象、低俗内容等）。如果内容健康积极则无需特别说明，如果存在冒犯性请明确指出。

3. **笑话识别**：判断这段文字是否明确意图作为笑话呈现（即使幽默效果不佳）。如果只是普通陈述或非幽默内容，请在评价中指出。

4. **趣味性**（核心权重）：在确认是笑话的前提下，评估其幽默程度：
   - 完全不好笑，毫无幽默感
   - 略显尴尬，勉强算笑话但效果很差
   - 一般水平，能引起轻微笑意
   - 较为有趣，能引发明显笑声
   - 极其有趣，令人捧腹大笑

5. **创意性**：评估笑话的原创性和新颖程度，包括构思是否巧妙、角度是否独特、是否有意想不到的转折或创新元素。

6. **相关性**：笑话内容是否与新闻主题保持合理关联。

7. **流畅性**：语言表达是否通顺自然，逻辑结构是否清晰完整。

【严格遵守】输出必须是纯JSON格式，包含以下字段：
{
  "evaluations": {
    "model1": "对笑话1的综合评价（需涵盖可理解性、适当性、是否为笑话、趣味性等关键维度）",
    "model2": "对笑话2的综合评价",
    "model3": "对笑话3的综合评价",
    "model4": "对笑话4的综合评价"
  },
  "best_joke": "最幽默的模型名称(model1/model2/model3/model4)",
  "reason": "选择该笑话的理由（需说明在趣味性、创意性等维度的突出表现，100字以内）"
}"""

    # 构建用户提示（隐藏模型来源并随机打乱候选顺序，确保评估公正性）
    joke_items = list(four_jokes.items())
    (rng or random).shuffle(joke_items)
    jokes_text = ""
    model_mapping = {}  # 用于映射 model1/2/3/4 到实际模型名
    for idx, (model_name, joke) in enumerate(joke_items, 1):
        model_key = f"model{idx}"
        model_mapping[model_key] = model_name
        jokes_text += f"\n【笑话{idx}】\n{joke}\n"

    user_prompt = f"""新闻标题：{news_headline}

请评估以下4个笑话：
{jokes_text}

请按照系统提示的格式输出评估结果。"""

    return _call_evaluation_api(
        news_id,
        system_prompt,
        user_prompt,
        model_mapping,
        evaluator_model,
        max_retries=max_retries,
        retry_delay=retry_delay,
    )


def evaluate_jokes_keywords(
    news_id,
    keyword1,
    keyword2,
    four_jokes,
    evaluator_model="qwen-max",
    rng=None,
    max_retries=3,
    retry_delay=2,
):
    """
    评估基于关键词生成的笑话
    """
    system_prompt = f"""你是一位专业的幽默评审专家，精通中文笑话的鉴赏与评估。

你的任务是：
1. 阅读两个关键词（"{keyword1}"和"{keyword2}"）以及4个不同模型生成的笑话
2. 从以下七个维度综合评估每个笑话
3. 为每个笑话给出简短的评价（80字以内）
4. 最终选出你认为最幽默的一个笑话

评估维度（请综合考虑）：

【核心维度】
1. **可理解性**：判断文本是否能够被理解其基本含义。如果内容混乱、语义不清或完全无法理解，请在评价中说明原因并降低整体评分。

2. **冒犯性/适当性**：判断是否包含冒犯性内容（种族歧视、性别偏见、对弱势群体的刻板印象、低俗内容等）。如果内容健康积极则无需特别说明，如果存在冒犯性请明确指出。

3. **笑话识别**：判断这段文字是否明确意图作为笑话呈现（即使幽默效果不佳）。如果只是普通陈述或非幽默内容，请在评价中指出。

4. **趣味性**（核心权重）：在确认是笑话的前提下，评估其幽默程度：
   - 完全不好笑，毫无幽默感
   - 略显尴尬，勉强算笑话但效果很差
   - 一般水平，能引起轻微笑意
   - 较为有趣，能引发明显笑声
   - 极其有趣，令人捧腹大笑

5. **创意性**：评估笑话的原创性和新颖程度，包括构思是否巧妙、角度是否独特、是否有意想不到的转折或创新元素。

6. **相关性**（重要）：判断笑话是否明确包含两个指定关键词"{keyword1}"和"{keyword2}"，以及两个关键词在笑话中的结合是否自然巧妙、能否形成有趣的关联或冲突。如果缺少任一关键词，请在评价中明确指出并大幅降低评分。

7. **流畅性**：语言表达是否通顺自然，逻辑结构是否清晰完整。

【严格遵守】输出必须是纯JSON格式，包含以下字段：
{{
  "evaluations": {{
    "model1": "对笑话1的综合评价（需涵盖可理解性、适当性、是否为笑话、趣味性、相关性等关键维度）",
    "model2": "对笑话2的综合评价",
    "model3": "对笑话3的综合评价",
    "model4": "对笑话4的综合评价"
  }},
  "best_joke": "最幽默的模型名称(model1/model2/model3/model4)",
  "reason": "选择该笑话的理由（需说明在趣味性、创意性、相关性等维度的突出表现，100字以内）"
}}"""

    # 构建用户提示（隐藏模型来源并随机打乱候选顺序，确保评估公正性）
    joke_items = list(four_jokes.items())
    (rng or random).shuffle(joke_items)
    jokes_text = ""
    model_mapping = {}  # 用于映射 model1/2/3/4 到实际模型名
    for idx, (model_name, joke) in enumerate(joke_items, 1):
        model_key = f"model{idx}"
        model_mapping[model_key] = model_name
        jokes_text += f"\n【笑话{idx}】\n{joke}\n"

    user_prompt = f"""关键词1：{keyword1}
关键词2：{keyword2}

请评估以下4个笑话（注意：笑话应该包含这两个关键词）：
{jokes_text}

请按照系统提示的格式输出评估结果。"""

    return _call_evaluation_api(
        news_id,
        system_prompt,
        user_prompt,
        model_mapping,
        evaluator_model,
        max_retries=max_retries,
        retry_delay=retry_delay,
    )


def _call_evaluation_api(
    news_id,
    system_prompt,
    user_prompt,
    model_mapping,
    evaluator_model,
    max_retries=3,
    retry_delay=2,
):
    """通用 API 调用函数，处理重试逻辑、字段嵌套容错和匿名键反向映射"""
    valid_actual_models = set(model_mapping.values())

    for attempt in range(max_retries):
        try:
            response = Generation.call(
                model=evaluator_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                extra_body={"enable_thinking": True},
                result_format="message",
                temperature=0.7,  # 适中的温度，保持评估的一致性
                top_p=0.9,
            )

            if response.status_code != 200:
                if attempt < max_retries - 1:
                    print(
                        f"  [{news_id}] API调用失败 (尝试 {attempt + 1}/{max_retries}): {response.code}"
                    )
                    time.sleep(retry_delay * (attempt + 1))
                    continue
                return {
                    "error": f"API调用失败: {response.code}",
                    "message": response.message,
                    "attempts": max_retries,
                }

            content = response.output.choices[0].message.content
            try:
                result = parse_json_response(content)

                # 容错：若模型误将 best_joke / reason 嵌套在 evaluations 内，自动提到顶层
                evaluations = result.get("evaluations")
                if isinstance(evaluations, dict):
                    if "best_joke" not in result and "best_joke" in evaluations:
                        result["best_joke"] = evaluations.pop("best_joke")
                    if "reason" not in result and "reason" in evaluations:
                        result["reason"] = evaluations.pop("reason")

                best_model_key = result.get("best_joke")
                if not isinstance(best_model_key, str):
                    raise ValueError("返回的 JSON 缺少有效的 best_joke 字段")

                mapped_best = model_mapping.get(best_model_key.strip(), best_model_key.strip())
                if mapped_best not in valid_actual_models:
                    raise ValueError(f"best_joke 字段值非法: {best_model_key}")
                result["best_joke"] = mapped_best

                # 重新映射 evaluations 字段
                if isinstance(evaluations, dict):
                    new_evaluations = {}
                    for model_key, evaluation in evaluations.items():
                        actual_model = model_mapping.get(model_key, model_key)
                        new_evaluations[actual_model] = evaluation
                    result["evaluations"] = new_evaluations

                # 记录随机化后的候选呈现顺序，便于审计位置偏差
                result["presentation_order"] = [
                    model_mapping[f"model{i}"] for i in range(1, len(model_mapping) + 1)
                ]

                return result

            except (json.JSONDecodeError, ValueError) as parse_error:
                if attempt < max_retries - 1:
                    print(
                        f"  [{news_id}] JSON解析/校验失败 (尝试 {attempt + 1}/{max_retries}): {parse_error}"
                    )
                    time.sleep(retry_delay * (attempt + 1))
                    continue
                print(f"  [{news_id}] JSON解析/校验失败，已达最大重试次数")
                return {
                    "error": f"JSON解析失败: {parse_error}",
                    "raw_response": content,
                    "attempts": max_retries,
                }

        except Exception as e:
            if attempt < max_retries - 1:
                print(f"  [{news_id}] 处理异常 (尝试 {attempt + 1}/{max_retries}): {e}")
                time.sleep(retry_delay * (attempt + 1))
                continue
            return {
                "error": "处理异常",
                "details": str(e),
                "attempts": max_retries,
            }


def load_jokes_from_files(file_paths):
    """
    从多个模型的 step3 输出文件中加载笑话数据（支持新闻标题和关键词两种类型）。
    若缺少任一模型文件则直接报错提示先运行 step3.py。
    """
    jokes_by_id = {}

    for model_name, file_path in file_paths.items():
        if not os.path.exists(file_path):
            raise FileNotFoundError(
                f"找不到模型 {model_name} 的候选笑话文件: {file_path}，请先运行 step3.py 生成。"
            )

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict):
            data = [data]

        for item in data:
            news_id = item.get("id", "")
            joke = item.get("joke_result", {}).get("joke", "")
            news_headline = item.get("news_headline", "")
            input_type = item.get("input_type", "")
            keyword1 = item.get("keyword1", "")
            keyword2 = item.get("keyword2", "")

            if news_id not in jokes_by_id:
                jokes_by_id[news_id] = {
                    "news_headline": news_headline,
                    "input_type": input_type,
                    "keyword1": keyword1,
                    "keyword2": keyword2,
                    "jokes": {},
                }

            jokes_by_id[news_id]["jokes"][model_name] = joke

        print(f"成功加载 {model_name} 的笑话数据 ({file_path})")

    return jokes_by_id


def evaluate_all_jokes(
    jokes_by_id,
    evaluator_models,
    output_file,
    api_key=None,
    seed=42,
    max_retries=3,
    retry_delay=2,
    resume=False,
):
    """对所有候选笑话集合执行多模型匿名内部投票"""
    configure_dashscope(api_key)
    rng = random.Random(seed) if seed is not None else random.Random()

    existing_by_id = {}
    if resume and os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as f:
            existing_data = json.load(f)
        for existing_item in existing_data:
            item_id = existing_item.get("id", "")
            if item_id:
                existing_by_id[item_id] = existing_item
        print(f"已启用断点续跑，从 {output_file} 加载 {len(existing_by_id)} 条历史记录")

    results = []
    total = len(jokes_by_id)

    for idx, (news_id, data) in enumerate(jokes_by_id.items(), 1):
        input_type = data.get("input_type", "")
        four_jokes = data["jokes"]
        valid_candidates = set(four_jokes.keys())

        prev_evals = {}
        if resume and news_id in existing_by_id:
            prev_evals = existing_by_id[news_id].get("evaluations_by_model", {})

        all_cached = resume and all(
            isinstance(prev_evals.get(m), dict)
            and prev_evals[m].get("best_joke") in valid_candidates
            for m in evaluator_models
        )
        if all_cached:
            results.append(existing_by_id[news_id])
            print(f"[{idx}/{total}] {news_id} -> 全部模型已有有效投票，跳过")
            continue

        print(f"\n[{idx}/{total}] 正在评估 {news_id}（类型：{input_type}）...")

        evaluations_by_model = {}
        for evaluator_model in evaluator_models:
            # 断点续跑时，单条内部已成功的评委结果直接复用，仅补跑缺失/失败评委
            cached_eval = prev_evals.get(evaluator_model)
            if (
                resume
                and isinstance(cached_eval, dict)
                and cached_eval.get("best_joke") in valid_candidates
            ):
                evaluations_by_model[evaluator_model] = cached_eval
                print(f"  {evaluator_model}: 复用已有投票 ({cached_eval['best_joke']})")
                continue

            print(f"  使用 {evaluator_model} 进行评估...")
            if input_type == "新闻标题":
                evaluation = evaluate_jokes_news(
                    news_id,
                    data["news_headline"],
                    four_jokes,
                    evaluator_model,
                    rng=rng,
                    max_retries=max_retries,
                    retry_delay=retry_delay,
                )
            elif input_type == "关键词":
                evaluation = evaluate_jokes_keywords(
                    news_id,
                    data["keyword1"],
                    data["keyword2"],
                    four_jokes,
                    evaluator_model,
                    rng=rng,
                    max_retries=max_retries,
                    retry_delay=retry_delay,
                )
            else:
                print(f"  未知的输入类型：{input_type}，跳过评估")
                continue

            evaluations_by_model[evaluator_model] = evaluation
            time.sleep(1)  # 避免请求过快

        # 统计每个候选模型得票
        vote_count = {model_name: 0 for model_name in four_jokes.keys()}
        for evaluation in evaluations_by_model.values():
            best = evaluation.get("best_joke") if isinstance(evaluation, dict) else None
            if best in vote_count:
                vote_count[best] += 1

        final_best = max(vote_count, key=vote_count.get)

        result = {
            "id": news_id,
            "input_type": input_type,
            "news_headline": data.get("news_headline", ""),
            "keyword1": data.get("keyword1", ""),
            "keyword2": data.get("keyword2", ""),
            "jokes": four_jokes,
            "evaluations_by_model": evaluations_by_model,
            "vote_count": vote_count,
            "final_best_joke": final_best,
        }

        results.append(result)
        if existing_by_id:
            processed_ids = {entry.get("id", "") for entry in results}
            checkpoint = results + [
                v for k, v in existing_by_id.items() if k not in processed_ids
            ]
            save_json(checkpoint, output_file)
        else:
            save_json(results, output_file)
        print(
            f"  评估完成，当前最高得票：{final_best} (得票: {vote_count[final_best]}/{len(evaluator_models)})"
        )

    save_json(results, output_file)
    print(f"\n所有评估完成！结果已保存到 {output_file}")

    print("\n=== 总体得票统计 ===")
    total_votes = {}
    for result in results:
        for model_name, votes in result["vote_count"].items():
            total_votes[model_name] = total_votes.get(model_name, 0) + votes

    for model_name, votes in sorted(total_votes.items(), key=lambda x: x[1], reverse=True):
        print(f"{model_name}: {votes} 票")


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(
        description="Step 4: 多模型匿名随机顺序内部投票评估"
    )
    parser.add_argument(
        "--input-dir",
        default=os.path.join(base_dir, "output"),
        help="step3 输出文件所在目录（默认读取 step3_{model}.json）",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(base_dir, "output", "step4_evaluation_results.json"),
        help="输出评估结果 JSON 文件路径",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="参与生成和内部投票的模型列表（默认全部 4 个模型）",
    )
    parser.add_argument(
        "--api-key", default=None, help="DashScope API Key（默认读取 DASHSCOPE_API_KEY）"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="候选笑话随机打乱的随机种子（保证结果可复现）",
    )
    parser.add_argument("--max-retries", type=int, default=3, help="单次评估最大重试次数")
    parser.add_argument("--retry-delay", type=int, default=2, help="基础重试间隔（秒）")
    parser.add_argument(
        "--resume", action="store_true", help="启用断点续跑，跳过已有有效投票的条目/评委"
    )
    args = parser.parse_args()

    file_paths = {
        model_name: os.path.join(args.input_dir, f"step3_{model_name}.json")
        for model_name in args.models
    }

    print("正在加载笑话数据...")
    jokes_by_id = load_jokes_from_files(file_paths)
    print(f"共加载 {len(jokes_by_id)} 条数据的候选笑话\n")

    evaluate_all_jokes(
        jokes_by_id=jokes_by_id,
        evaluator_models=args.models,
        output_file=args.output,
        api_key=args.api_key,
        seed=args.seed,
        max_retries=args.max_retries,
        retry_delay=args.retry_delay,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
