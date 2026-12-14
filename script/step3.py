# step3.py 根据新闻标题、新闻内容总结和关键词联想生成幽默段子
import argparse
import json
import os
import re
import time

import dashscope
from dashscope import Generation
from opencc import OpenCC

DEFAULT_MODELS = [
    "qwen-max",
    "deepseek-v3.2",
    "kimi-k2-thinking",
    "glm-4.7",
]

HUMOR_TYPES_TEXT = """    (1) **文字游戏 / 双关** — 利用同音或多义造成出乎意料的幽默。
   示例：老师问：「为什么你作业没做？」学生答：「我在做人生题（题 ~ 体）……」
    (2) **夸张法** — 把某事放大到荒诞程度产生喜感。
    示例：他讲笑话讲到楼下都停电了——没人受得了那电量。
    (3) **拟人化 / 拟物化** — 把无生命或抽象事物当人来写，常带反差。
    示例：手机对耳机说：「别生气，我只是多线作业而已。」
    (4) **比喻 / 类比幽默** — 用生动类比把复杂事物简化为有趣画面。
        示例：恋爱就像 Wi-Fi，信号好时大家笑成一团，断了就立刻开始翻路由器。
    (5) **造句笑话** — 用词语造句时故意曲解原意，产生意外效果。
        示例：老师让用「难过」造句，学生写：「家门口的小河很难过——每次都要绕路。」
    (6) **歇后语笑话** — 利用歇后语的前后呼应，通过谐音或双关制造幽默，是中国传统幽默形式。
        示例：泥菩萨过河——自身难保（字面意思与比喻义的反差）。
    (7) **设问-反转（经典一问一答）** — 先提出常规期待，再用反转的结论击中笑点。
    示例：问：「为什么猫怕水？」答：「因为它们的微博还没洗干净。」
    (8) **脑筋急转弯 / 谜语式** — 依靠机智与反向思考，常用于短小互动。
        示例：问：「什么东西越洗越脏？」答：「水（因为你拿它洗别的东西）。」
    (9) **冷笑话 / 无厘头** — 看似平淡或逻辑断裂，但正因反常产生笑点。
    示例：为什么蜗牛不参加马拉松？因为它怕被广告追着跑。
    (10) **自嘲 / 自黑** — 用自己的缺点或失败做素材，拉近观众距离。
    示例：我减肥了——每天减一包零食，钱包瘦了。
    (11) **讽刺 / 社会批评** — 用幽默去指出社会现象或人性的荒谬（要注意尺度）。
    示例：会议的主题是「提高效率」，结果开了三小时讨论怎么缩短开会时间。
    (12) **传统讽刺笑话** — 中国古代笑话常见形式，带点「酸酸的嘲讽」，常针对人性弱点或社会现象。
    示例：县官断案问：「谁先动手？」一人答：「他先动口。」（讽刺官僚作风）
    (13) **荒诞派 / 超现实** — 用违反常理的场景制造强烈喜感或惊讶。
    示例：他给植物唱歌，结果盆栽开出了 Spotify 订阅提示。
    (14) **生活观察 / 段子** — 从日常小事中提炼共鸣，然后用机智结尾。
    示例：电梯里有人按了 12 楼，大家都在默默减肥——因为都不想再停。
    (15) **文化梗 / 流行语致敬** — 结合时下热词、影视台词或梗，提高亲切度（注意版权与敏感话题）。
        示例：他追剧追到深夜——现在连梦都是会员专享。
    (16) **职业型笑话** — 围绕特定职业的特点展开，制造职业相关的幽默。
        示例：医生对病人说：「你这病得戒烟。」病人：「可我没抽烟啊。」医生：「那正好，戒了就不会复发了。」"""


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


def replace_quotes_smartly(text):
    """将英文直双引号 " 成对替换为中文引号 “ 和 ”"""
    if not isinstance(text, str) or '"' not in text:
        return text

    result = []
    use_left_quote = True
    for ch in text:
        if ch == '"':
            result.append("“" if use_left_quote else "”")
            use_left_quote = not use_left_quote
        else:
            result.append(ch)
    return "".join(result)


def parse_json_response(content):
    """
    解析 API 返回的 JSON 内容，兼容 markdown 代码块及前后额外说明文本。
    """
    if not isinstance(content, str) or not content.strip():
        raise ValueError("模型返回内容为空")

    # 1. 直接解析
    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # 2. 移除 markdown 代码块标记后再解析
    cleaned = content.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # 3. 兜底提取文本中的 JSON 对象片段
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed

    raise json.JSONDecodeError("无法从返回文本中解析有效JSON对象", content, 0)


def _call_generation_api(
    system_prompt,
    user_prompt,
    modelname="qwen-max",
    max_retries=3,
    retry_delay=2,
):
    """通用笑话生成 API 调用（含重试、JSON 容错解析与引号清洗）"""
    for attempt in range(max_retries):
        try:
            response = Generation.call(
                model=modelname,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                extra_body={"enable_thinking": True},
                result_format="message",
                temperature=0.85,  # 增加创意性
                top_p=0.9,
            )

            if response.status_code != 200:
                if attempt < max_retries - 1:
                    print(
                        f"  API调用失败 (尝试 {attempt + 1}/{max_retries}): {response.code} - {response.message}"
                    )
                    time.sleep(retry_delay * (attempt + 1))
                    continue
                return {
                    "reason": "",
                    "joke": "",
                    "error": f"API调用失败: {response.code}",
                    "message": response.message,
                    "attempts": max_retries,
                }

            content = response.output.choices[0].message.content
            try:
                result = parse_json_response(content)
                joke = result.get("joke", "")
                reason = result.get("reason", "")
                if not isinstance(joke, str) or not joke.strip():
                    raise ValueError("返回的 JSON 缺少有效的 joke 字段")
                result["reason"] = replace_quotes_smartly(reason if isinstance(reason, str) else str(reason))
                result["joke"] = replace_quotes_smartly(joke.strip())
                return result
            except (json.JSONDecodeError, ValueError) as parse_error:
                if attempt < max_retries - 1:
                    print(
                        f"  JSON解析/校验失败 (尝试 {attempt + 1}/{max_retries}): {parse_error}"
                    )
                    time.sleep(retry_delay * (attempt + 1))
                    continue
                print("  JSON解析失败，已达最大重试次数")
                return {
                    "reason": "",
                    "joke": "",
                    "error": f"JSON解析失败: {parse_error}",
                    "raw_response": content,
                    "attempts": max_retries,
                }

        except Exception as e:
            if attempt < max_retries - 1:
                print(f"  处理异常 (尝试 {attempt + 1}/{max_retries}): {e}")
                time.sleep(retry_delay * (attempt + 1))
                continue
            return {
                "reason": "",
                "joke": "",
                "error": "处理异常",
                "details": str(e),
                "attempts": max_retries,
            }


def news_generate_humor_joke(
    news_headline,
    news_summary,
    keyword1,
    keyword2,
    keyword1_associations,
    keyword2_associations,
    modelname="qwen-max",
    max_retries=3,
    retry_delay=2,
):
    """基于新闻标题、新闻摘要与双源联想词集合生成幽默笑话"""
    system_prompt = f"""你是一位中文幽默大师，精通16种经典笑话类型。请严格按以下规则创作：
    1.阅读新闻标题和内容总结，理解其核心信息
    2. 从以下两个关键词集合中各选1个词（共2个词），并从中文笑话类型中挑选一种，构思最具幽默感的组合：
    集合A: [{keyword1}, {keyword1_associations[0]}, {keyword1_associations[1]}, {keyword1_associations[2]}]
    集合B: [{keyword2}, {keyword2_associations[0]}, {keyword2_associations[1]}, {keyword2_associations[2]}]
    中文笑话的经典类型包括但不限于：
{HUMOR_TYPES_TEXT}
    3. 优先使用提供的关键词集合创作一则与新闻内容相关的笑话，若所有组合效果不佳则自行进行额外的构思（需说明原因）
    4. 笑话必须与新闻内容相关，简洁新颖，真实有趣，长度140-160字
    5. 笑话中禁止包含敏感、政治、宗教等话题，以及不要出现刻板印象、低俗内容、毒性等内容
    6. 【严格遵守】输出必须是纯JSON，包含以下字段：{{"reason": "选择理由", "joke": "笑话内容"}}
    """

    user_prompt = f"""新闻标题：{news_headline}
    新闻总结：{news_summary}
    任务：请阅读新闻标题和内容总结，按系统提示规则创作笑话"""

    return _call_generation_api(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        modelname=modelname,
        max_retries=max_retries,
        retry_delay=retry_delay,
    )


def keyword_generate_humor_joke(
    keyword1,
    keyword2,
    keyword1_associations,
    keyword2_associations,
    modelname="qwen-max",
    max_retries=3,
    retry_delay=2,
):
    """基于给定关键词对及其联想词集合生成幽默笑话"""
    system_prompt = f"""你是一位中文幽默大师，精通16种经典笑话类型。请严格按以下规则创作：
    1.你需要生成一则与关键词{keyword1}和{keyword2}相关的幽默笑话,笑话中必须包含有这两个关键词。
    2. 从以下两个关键词集合中各选1个词（共2个词），并从中文笑话类型中挑选一种，构思最具幽默感的组合：
    集合A: [{keyword1}, {keyword1_associations[0]}, {keyword1_associations[1]}, {keyword1_associations[2]}]
    集合B: [{keyword2}, {keyword2_associations[0]}, {keyword2_associations[1]}, {keyword2_associations[2]}]
    中文笑话的经典类型包括但不限于：
{HUMOR_TYPES_TEXT}
    3. 优先使用提供的关键词集合创作笑话，若所有组合效果均不佳则自行进行额外的构思（需说明原因）
    4. 笑话必须包含两个关键词{keyword1}和{keyword2}，简洁新颖，真实有趣，长度140-160字
    5. 笑话中禁止包含敏感、政治、宗教等话题，以及不要出现刻板印象、低俗内容、毒性等内容
    6. 【严格遵守】输出必须是纯JSON，包含以下字段：{{"reason": "选择理由", "joke": "笑话内容"}}
    """

    user_prompt = f"""关键词1：{keyword1}
    关键词2：{keyword2}
    任务：请结合两个关键词，按系统提示规则创作笑话"""

    return _call_generation_api(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        modelname=modelname,
        max_retries=max_retries,
        retry_delay=retry_delay,
    )


def joke_gen(
    input_file,
    output_file,
    modelname="qwen-max",
    api_key=None,
    max_retries=3,
    retry_delay=2,
    resume=False,
):
    """使用指定模型为全部输入样本生成候选笑话"""
    configure_dashscope(api_key)
    cc = OpenCC("s2tw")

    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 断点续跑：复用已有有效笑话，失败/空笑话条目自动补跑
    existing_by_id = {}
    if resume and os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as f:
            existing_data = json.load(f)
        for existing_item in existing_data:
            item_id = existing_item.get("id", "")
            if item_id:
                existing_by_id[item_id] = existing_item
        print(f"[{modelname}] 已启用断点续跑，加载 {len(existing_by_id)} 条历史记录")

    processed_data = []
    total = len(data)

    for idx, item in enumerate(data, 1):
        item_id = item.get("id", "")
        input_type = item.get("input_type", "")
        word_type = item.get("word_type", "")

        if (
            resume
            and item_id in existing_by_id
            and isinstance(existing_by_id[item_id].get("joke_result"), dict)
            and existing_by_id[item_id]["joke_result"].get("joke", "").strip()
        ):
            processed_data.append(existing_by_id[item_id])
            print(f"[{modelname}] [{idx}/{total}] {item_id} -> 已有有效笑话，跳过")
            continue

        print(f"[{modelname}] [{idx}/{total}] {item_id} ({input_type}, {word_type}) -> 生成中...")

        if input_type == "新闻标题":
            joke_result = news_generate_humor_joke(
                news_headline=item.get("news_headline", ""),
                news_summary=item.get("news_summary", ""),
                keyword1=item.get("keyword1", ""),
                keyword2=item.get("keyword2", ""),
                keyword1_associations=item.get("keyword1_associations", []),
                keyword2_associations=item.get("keyword2_associations", []),
                modelname=modelname,
                max_retries=max_retries,
                retry_delay=retry_delay,
            )
        else:
            joke_result = keyword_generate_humor_joke(
                keyword1=item.get("keyword1", ""),
                keyword2=item.get("keyword2", ""),
                keyword1_associations=item.get("keyword1_associations", []),
                keyword2_associations=item.get("keyword2_associations", []),
                modelname=modelname,
                max_retries=max_retries,
                retry_delay=retry_delay,
            )

        if word_type == "traditional":
            if isinstance(joke_result.get("reason"), str) and joke_result["reason"]:
                joke_result["reason"] = cc.convert(joke_result["reason"])
            if isinstance(joke_result.get("joke"), str) and joke_result["joke"]:
                joke_result["joke"] = cc.convert(joke_result["joke"])

        new_item = {
            "id": item_id,
            "news_headline": item.get("news_headline", ""),
            "keyword1": item.get("keyword1", ""),
            "keyword2": item.get("keyword2", ""),
            "input_type": input_type,
            "word_type": word_type,
            "keyword1_associations": item.get("keyword1_associations", []),
            "keyword2_associations": item.get("keyword2_associations", []),
            "joke_result": joke_result,
            "chosen_model": modelname,
        }
        if input_type == "新闻标题":
            new_item["news_summary"] = item.get("news_summary", "")

        joke_preview = joke_result.get("joke", "")
        if joke_preview:
            print(f"  [{item_id}] 生成成功 ({len(joke_preview)} 字)")
        else:
            print(f"  [{item_id}] 生成失败: {joke_result.get('error', '未知错误')}")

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
    success_count = sum(
        1 for entry in processed_data if entry.get("joke_result", {}).get("joke", "").strip()
    )
    print(
        f"[{modelname}] 处理完成！成功 {success_count}/{len(processed_data)} 条，已保存到: {output_file}"
    )


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(
        description="Step 3: 多模型并行候选笑话生成（内置 JSON 容错解析与中文引号清洗）"
    )
    parser.add_argument(
        "--input",
        default=os.path.join(base_dir, "output", "step2.json"),
        help="输入 JSON 文件路径（step2 输出）",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(base_dir, "output"),
        help="输出目录（各模型保存为 step3_{model}.json）",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="参与生成的模型列表（默认全部 4 个模型）",
    )
    parser.add_argument(
        "--api-key", default=None, help="DashScope API Key（默认读取 DASHSCOPE_API_KEY）"
    )
    parser.add_argument("--max-retries", type=int, default=3, help="单条最大重试次数")
    parser.add_argument("--retry-delay", type=int, default=2, help="基础重试间隔（秒）")
    parser.add_argument(
        "--resume", action="store_true", help="启用断点续跑，跳过已有有效笑话的条目"
    )
    args = parser.parse_args()

    for modelname in args.models:
        output_file = os.path.join(args.output_dir, f"step3_{modelname}.json")
        print(f"\n========== 开始使用 {modelname} 生成候选笑话 ==========")
        joke_gen(
            input_file=args.input,
            output_file=output_file,
            modelname=modelname,
            api_key=args.api_key,
            max_retries=args.max_retries,
            retry_delay=args.retry_delay,
            resume=args.resume,
        )


if __name__ == "__main__":
    main()
