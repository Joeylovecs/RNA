"""
推理步骤分析程序
分析正负样本的推理步骤，调用 DeepSeek API（开启深度思考模式）

本文件内置一个轻量 DeepSeek OpenAI 兼容客户端（仅在 jieshi 目录内使用），
以避免依赖全局 openai SDK（环境中 httpx 版本与 openai 不兼容导致 proxies 报错）。
不修改项目其他代码。
"""

import json
import sys
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime

import requests


class SafeDeepseekModel:
    """一个最小可用的 DeepSeek OpenAI 兼容客户端，仅在 jieshi 内使用。

    目的：
    - 避免使用 openai 官方 SDK，从而绕过 httpx Client(proxies=...) 的版本冲突。
    - 只实现 chat.completions 所需的最小功能。
    - 兼容 analyze_reasoning 里期待的返回值结构 (text, metadata)。

    注意：
    - 深度思考模式（enable_thinking=True）这里不修改 messages 的特殊模板，只在结果中解析
      返回文本中的 <think>...</think> 片段并回传标记信息；若上游模型支持，会自动出现。
    - API Key 与 Base URL 默认与 agent/model.py 中一致，亦可通过环境变量覆盖：
      DS_API_KEY, DS_BASE_URL。
    """

    def __init__(
        self,
        model_name: str = "DeepSeek-V3.1",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: int = 120,
    ) -> None:
        self.model_name = model_name
        # 默认沿用仓库里 agent/model.py 的配置，可被环境变量覆盖
        self.base_url = (
            base_url
            or os.getenv("DS_BASE_URL")
            or "https://llmapi.paratera.com/v1/"
        )
        self.api_key = (
            api_key
            or os.getenv("DS_API_KEY")
            or "sk-pnL7eGjeAR39jSECFohDoQ"
        )
        self.timeout = timeout

        # 归一化，确保以 / 结尾
        if not self.base_url.endswith("/"):
            self.base_url += "/"

        self._session = requests.Session()
        self._headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = self.base_url + path.lstrip("/")
        resp = self._session.post(
            url, headers=self._headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def query(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.8,
        max_tokens: int = 2048,
        enable_thinking: bool = False,
        n: int = 1,
        top_p: float = 1.0,
        stop: Optional[List[str]] = None,
        retries: int = 6,
        retry_interval: float = 5.0,
    ) -> Tuple[str, Dict[str, Any]]:
        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "n": 1,  # 部分代理不支持 n>1
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        if stop:
            payload["stop"] = stop

        last_err: Optional[Exception] = None
        for _ in range(max(1, retries)):
            try:
                data = self._post("chat/completions", payload)
                # 兼容不同代理返回格式（OpenAI 兼容）
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message", {})
                content = msg.get("content", "") or choice.get("text", "")

                metadata = self._extract_thinking_meta(
                    content, prompt, enable_thinking)
                return content, metadata
            except Exception as e:
                last_err = e
                time.sleep(retry_interval)

        # 重试后仍失败
        raise RuntimeError(f"DeepSeek API request failed: {last_err}")

    @staticmethod
    def _extract_thinking_meta(content: str, prompt: str, enable_thinking: bool) -> Dict[str, Any]:
        thinking_info: Dict[str, Any] = {"has_thinking": False}
        if enable_thinking and content:
            # 简单解析 <think>...</think>
            start_tag, end_tag = "<think>", "</think>"
            if start_tag in content and end_tag in content:
                s = content.find(start_tag) + len(start_tag)
                e = content.find(end_tag, s)
                if e > s:
                    thinking = content[s:e].strip()
                    answer = (content[e + len(end_tag):]).strip()
                    thinking_info = {
                        "has_thinking": True,
                        "thinking_length": len(thinking),
                        "thinking_content": thinking,
                        "answer_content": answer,
                    }
        return {
            "prompt": prompt,
            "enable_thinking": enable_thinking,
            "thinking_info": thinking_info,
        }


def build_prompt_for_positive(table: str, question: str, reasoning_steps: list, final_answer: str) -> str:
    """
    为正向样本构建 prompt
    """
    prompt = f"""You are an expert in reasoning step analysis. You need to analyze the reasoning steps for a table-based question where the final answer is CORRECT.

IMPORTANT: Follow the output format and headings EXACTLY as specified below. Explanations must be in English.

**Table:**
{table}

**Question:**
{question}

**Reasoning Steps (cumulative format):**
"""
    for i, step in enumerate(reasoning_steps, 1):
        prompt += f"\nStep {i}:\n{step}\n"

    prompt += f"""
**Final Answer:** {final_answer} (CORRECT)

# Positive sample analysis (4 dimensions)
Analyze each step sequentially. For every correct step, use the following EXACT headings and provide English explanations:

For each correct step i, output exactly:

**Step i Analysis (RIGHT):**
- **Necessity Analysis**: [explain why the step is indispensable; what would be lost if skipped]
- **Logical Connection**: [explain how this step depends on previous steps; logical dependencies]
- **Data Interpretation**: [how the table data is correctly interpreted and applied; cite specific rows/columns/values]
- **Reasoning Pattern**: [identify the reasoning strategy used, e.g., filtering, aggregation, comparison, lookup, join, validation]

Requirements:
- Use English for all explanations.
- Analyze ALL steps until the final answer.
- Always cite concrete table data (row numbers, column values) when relevant.
- For cumulative steps, only analyze the NEW content introduced at each step.
"""
    return prompt


def build_prompt_for_negative(table: str, question: str, reasoning_steps: list, final_answer: str, correct_answer: list) -> str:
    """
    为负向样本构建 prompt
    """
    prompt = f"""You are an expert in reasoning step analysis. You need to analyze the reasoning steps for a table-based question where the final answer is INCORRECT.

IMPORTANT: Follow the output format and headings EXACTLY as specified below. Explanations must be in English.

**Table:**
{table}

**Question:**
{question}

**Reasoning Steps (cumulative format):**
"""
    for i, step in enumerate(reasoning_steps, 1):
        prompt += f"\nStep {i}:\n{step}\n"

    prompt += f"""
**Final Answer:** {final_answer} (INCORRECT - should be {correct_answer})

# Negative sample analysis (error-focused, 5 dimensions)
Two phases:
- Phase 1 (before the first error): For each correct step i < error, output exactly:

**Step i Analysis (RIGHT):**
- **Necessity Analysis**: [why indispensable]
- **Logical Connection**: [logical dependency]
- **Data Interpretation**: [table data interpretation with concrete row/column/value citations]

- Phase 2 (the FIRST error step only): output exactly:

**Step N Analysis (ERROR) - Error Type Focus:**
- **Intent Analysis**: [intended purpose of this step]
- **Error Type Classification**:
    - **Error Type**: [one of Data Retrieval Error / Logical Reasoning Error / Conceptual Understanding Error / Scope Definition Error / Calculation Error]
    - **Manifestation**: [what exactly went wrong]
    - **Root Cause**: [why it went wrong]
    - **Impact Assessment**: [severity and impact on the final answer]
- **Correct Reasoning Path**: [the correct reasoning path using table data and prior correct steps]
- **Prevention Suggestions**: [practical suggestions to avoid similar errors]

Rules:
- Use English for all explanations and headings.
- STOP immediately after analyzing the FIRST error; do NOT analyze any subsequent steps.
- Always cite concrete table data (row numbers, column values).
- For cumulative steps, only analyze the NEW content introduced at each step.
"""
    return prompt


def extract_new_content_from_step(current_step: str, previous_step: str = "") -> str:
    """
    从累积步骤中提取新增内容
    """
    if not previous_step:
        return current_step

    # 简单方法：如果当前步骤包含前一步骤，则提取差异
    if previous_step in current_step:
        new_content = current_step.replace(previous_step, "").strip()
        return new_content

    return current_step


# =============== 新增：按步累计逐次提示模板（per-step 模式） ===============
def build_per_step_prompt_positive(
        table: str,
        question: str,
        cumulative_step: str,
        final_answer: str,
        step_index: int,
) -> str:
    """正样本：分析当前对话中提供的整段累积步骤（至第 k 步）。

    需要模型基于当次给定的表格、问题与步骤整体进行判断：若全都合理，给出 STATUS: RIGHT；
    若存在错误，则给出 STATUS: ERROR，并指出错误点和原因。
    """
    return f"""You are an expert in step-wise reasoning analysis. In a fresh conversation, evaluate the PROVIDED steps together (cumulative up to the current step). The final answer is known to be CORRECT for this sample, but you must still judge whether the PRESENTED steps are logically valid so far.

IMPORTANT:
- Begin your response with exactly one line: STATUS: RIGHT or STATUS: ERROR
- If RIGHT, provide the following sections in English:
    **Step {step_index} Analysis (RIGHT):**
    - **Necessity Analysis**: [why the provided steps are indispensable]
    - **Logical Connection**: [how the steps depend on each other]
    - **Data Interpretation**: [interpret relevant table data; cite rows/columns/values]
    - **Reasoning Pattern**: [e.g., filtering, aggregation, comparison, lookup, join, validation]
- If ERROR, explain clearly what is wrong in the provided steps and why.

Do NOT mark ERROR merely because intermediate concrete values or enumerations are omitted. Only mark ERROR when the reasoning logic or data interpretation contradicts the table or applies an invalid criterion.

Context
**Table:**
{table}

**Question:**
{question}

**Provided Steps (cumulative up to step {step_index}):**
{cumulative_step}

**Known Final Answer (for reference):** {final_answer}
"""


def build_per_step_prompt_negative(
        table: str,
        question: str,
        cumulative_step: str,
        final_answer: str,
        correct_answer: list,
        step_index: int,
) -> str:
    """负样本：在全新对话中评估“当前提供的累积步骤（至第 k 步）”是否包含错误。

    输出第一行状态：
    - STATUS: RIGHT   （到目前为止无错误，可继续后续步骤）
    - STATUS: ERROR   （在已给步骤中存在错误；聚焦并解释首个错误）
    """
    return f"""You are an expert in step-wise error detection for table reasoning. In a fresh conversation, evaluate the PROVIDED steps together (cumulative up to the current step). The final answer is INCORRECT for this sample; the correct answer should be {correct_answer}. Judge whether the PRESENTED steps contain an error.

INSTRUCTIONS:
- If the provided steps are still correct so far, output exactly:
    STATUS: RIGHT
    **Step {step_index} Analysis (RIGHT):**
    - **Necessity Analysis**: [why the provided steps are indispensable]
    - **Logical Connection**: [how the steps depend on each other]
    - **Data Interpretation**: [interpret relevant table data; cite rows/columns/values]
- If there is an error in the provided steps (focus on the FIRST error), output exactly:
    STATUS: ERROR
    **Step {step_index} Analysis (ERROR) - Error Type Focus:**
    - **Intent Analysis**: [intended purpose]
    - **Error Type Classification**:
        - **Error Type**: [Data Retrieval Error / Logical Reasoning Error / Conceptual Understanding Error / Scope Definition Error / Calculation Error]
        - **Manifestation**: [what went wrong]
        - **Root Cause**: [why it went wrong]
        - **Impact Assessment**: [impact on the final answer]
    - **Correct Reasoning Path**: [provide the correct path using table data]
    - **Prevention Suggestions**: [practical suggestions]

Rules:
- Use English for all explanations and headings.
- Analyze only based on the provided steps in this turn.
 - Do NOT mark ERROR merely because intermediate concrete values or enumerations are omitted. Missing enumerations can be acceptable if the step logically sets up selection/filtering/comparison correctly.

Context
**Table:**
{table}

**Question:**
{question}

**Provided Steps (cumulative up to step {step_index}):**
{cumulative_step}

**Final Answer (INCORRECT):** {final_answer}  (Correct should be {correct_answer})
"""


def _parse_status_line(text: str) -> str:
    """解析模型输出第一行的 STATUS。返回 'RIGHT' | 'ERROR' | ''。"""
    if not text:
        return ""
    first_line = text.strip().splitlines()[0].strip().lower()
    if first_line.startswith("status:"):
        val = first_line.split(":", 1)[1].strip()
        if val.lower().startswith("right"):
            return "RIGHT"
        if val.lower().startswith("error"):
            return "ERROR"
    # 兼容：若未严格按格式，尽力检测关键词
    if "status: right" in first_line:
        return "RIGHT"
    if "status: error" in first_line:
        return "ERROR"
    return ""


def analyze_sample(sample: dict, model: SafeDeepseekModel, is_positive: bool, log_dir: Optional[str] = None, mode: str = "per_step") -> dict:
    """
    分析单个样本
    """
    idx = sample["idx"]
    table = sample["table"]
    question = sample["question"]
    reasoning_steps = sample["reasoning_steps"]
    final_answer = sample["final_answer"]
    # 保留 correct_answer；正样本若缺失则回退为 [final_answer]
    correct_answer = sample.get("answer")
    if correct_answer is None or (is_positive and (correct_answer == [] or correct_answer == "")):
        fallback = sample.get("final_answer")
        correct_answer = [fallback] if isinstance(
            fallback, str) else (fallback or [])
    is_correct = sample.get("is_correct", False)

    print(f"\n{'='*80}")
    print(f"分析样本 idx={idx}, 类型={'正样本' if is_positive else '负样本'}")
    print(f"问题: {question}")
    print(f"推理步骤数: {len(reasoning_steps)}")
    print(f"{'='*80}\n")

    # 根据模式选择：batch（一次性给全体步骤）或 per_step（逐步累计调用）
    if mode == "batch":
        print("调用 DeepSeek API（batch，一次性分析所有步骤）...")
        # 构建 prompt
        if is_positive:
            prompt = build_prompt_for_positive(
                table, question, reasoning_steps, final_answer)
        else:
            prompt = build_prompt_for_negative(
                table, question, reasoning_steps, final_answer, correct_answer)

        try:
            response, metadata = model.query(
                prompt=prompt,
                system="You are a reasoning analysis expert with deep thinking capabilities.",
                temperature=0.3,
                max_tokens=24576,
                enable_thinking=True,
            )
            print("API 调用成功！")
            thinking_info = metadata.get("thinking_info", {})
            has_thinking = thinking_info.get("has_thinking", False)
            result = {
                "idx": idx,
                "mode": "batch",
                "final_answer": final_answer,
                "correct_answer": correct_answer,
                "analysis": response,
            }
            if has_thinking:
                result["thinking_content"] = thinking_info.get(
                    "thinking_content", "")
                result["answer_content"] = thinking_info.get(
                    "answer_content", "")
                result["thinking_length"] = thinking_info.get(
                    "thinking_length", 0)
            # 写日志
            if log_dir:
                try:
                    kind = "positive" if is_positive else "negative"
                    out_folder = os.path.join(log_dir, kind)
                    os.makedirs(out_folder, exist_ok=True)
                    log_path = os.path.join(out_folder, f"{idx}.txt")
                    with open(log_path, "w", encoding="utf-8") as lf:
                        lf.write(f"time: {datetime.now().isoformat()}\n")
                        lf.write(f"type: {kind}\n")
                        lf.write(f"mode: batch\n")
                        lf.write(f"idx: {idx}\n")
                        lf.write(f"question: {question}\n")
                        lf.write(f"final_answer: {final_answer}\n")
                        lf.write(f"correct_answer: {correct_answer}\n")
                        lf.write("\n==== PROMPT ====\n")
                        lf.write(prompt)
                        lf.write("\n\n==== RESPONSE ====\n")
                        lf.write(response)
                except Exception as log_e:
                    print(f"写日志失败 idx={idx}: {log_e}")
            return result
        except Exception as e:
            print(f"API 调用失败: {e}")
            if log_dir:
                try:
                    kind = "positive" if is_positive else "negative"
                    out_folder = os.path.join(log_dir, kind)
                    os.makedirs(out_folder, exist_ok=True)
                    log_path = os.path.join(out_folder, f"{idx}.txt")
                    with open(log_path, "w", encoding="utf-8") as lf:
                        lf.write(f"time: {datetime.now().isoformat()}\n")
                        lf.write(f"type: {kind}\n")
                        lf.write(f"mode: batch\n")
                        lf.write(f"idx: {idx}\n")
                        lf.write(f"question: {question}\n")
                        lf.write(f"error: {e}\n")
                except Exception:
                    pass
            return {"idx": idx, "mode": "batch", "error": str(e)}

    # per_step 模式：逐步累计调用
    print("调用 DeepSeek API（per_step，逐步累计分析每一步）...")
    step_results: List[Dict[str, Any]] = []
    first_error_index: Optional[int] = None
    for i, cum_step in enumerate(reasoning_steps, start=1):
        # 全新对话：仅基于当次提供的表格、问题、累积到当前步的步骤
        print(f"[idx={idx}] 当前读取的推理步骤（累计到第 {i} 步）：\n{cum_step}")

        if is_positive:
            step_prompt = build_per_step_prompt_positive(
                table, question, cum_step, final_answer, i
            )
        else:
            step_prompt = build_per_step_prompt_negative(
                table, question, cum_step, final_answer, correct_answer, i
            )
        try:
            response, metadata = model.query(
                prompt=step_prompt,
                system="You are a reasoning analysis expert with deep thinking capabilities.",
                temperature=0.3,
                max_tokens=20000,
                enable_thinking=True,
            )
            status = _parse_status_line(response)
            if not status:
                status = "RIGHT"
            thinking_info = metadata.get("thinking_info", {})
            has_thinking = thinking_info.get("has_thinking", False)
            record: Dict[str, Any] = {
                "step_index": i,
                "cumulative_step": cum_step,
                "status": status or ("RIGHT" if is_positive else ""),
                "analysis": response,
            }
            if has_thinking:
                record["thinking_content"] = thinking_info.get(
                    "thinking_content", "")
                record["answer_content"] = thinking_info.get(
                    "answer_content", "")
                record["thinking_length"] = thinking_info.get(
                    "thinking_length", 0)
            step_results.append(record)

            # 负样本：遇到首个错误就停止
            if not is_positive and status == "ERROR":
                first_error_index = i
                break

        except Exception as e:
            step_results.append({
                "step_index": i,
                "cumulative_step": cum_step,
                "error": str(e),
            })
            # 出错时，负样本继续下一步尝试，正样本也继续，避免整体失败
            continue

    result: Dict[str, Any] = {
        "idx": idx,
        "mode": "per_step",
        "final_answer": final_answer,
        "correct_answer": correct_answer,
        "step_count": len(reasoning_steps),
        "step_analyses": step_results,
    }
    if first_error_index is not None:
        result["first_error_step"] = first_error_index

    # 写日志（可选）
    if log_dir:
        try:
            kind = "positive" if is_positive else "negative"
            out_folder = os.path.join(log_dir, kind)
            os.makedirs(out_folder, exist_ok=True)
            log_path = os.path.join(out_folder, f"{idx}.txt")
            with open(log_path, "w", encoding="utf-8") as lf:
                lf.write(f"time: {datetime.now().isoformat()}\n")
                lf.write(f"type: {kind}\n")
                lf.write(f"mode: per_step\n")
                lf.write(f"idx: {idx}\n")
                lf.write(f"question: {question}\n")
                lf.write(f"final_answer: {final_answer}\n")
                lf.write(f"correct_answer: {correct_answer}\n")
                for rec in step_results:
                    lf.write("\n==== STEP ====\n")
                    lf.write(f"step_index: {rec.get('step_index')}\n")
                    lf.write(f"status: {rec.get('status', '')}\n")
                    lf.write("CURRENT_READ_STEP (fed to model)\n")
                    lf.write(rec.get("cumulative_step", "") + "\n")
                    lf.write("ANALYSIS\n")
                    lf.write(rec.get("analysis", rec.get("error", "")) + "\n")
        except Exception as log_e:
            print(f"写日志失败 idx={idx}: {log_e}")

    return result

    print(f"\n{'='*80}")
    print("所有样本处理完成！")
    print(f"正样本结果(JSONL，每条一行): {pos_path}")
    print(f"负样本结果(JSONL，每条一行): {neg_path}")
    print(f"{'='*80}")
    # 上层 main 负责打印收尾信息


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="分析推理步骤")
    parser.add_argument("--resume", type=int, required=True, help="起始索引（从0开始）")
    parser.add_argument("--stop_at", type=int, required=True, help="结束索引（不包含）")
    parser.add_argument("--positive_file", type=str,
                        default="../training_data_new/positive_samples_standardized.jsonl",
                        help="正样本文件路径")
    parser.add_argument("--negative_file", type=str,
                        default="../training_data_new/negative_samples_standardized.jsonl",
                        help="负样本文件路径")
    parser.add_argument("--output_dir", type=str,
                        default="./analysis_output",
                        help="输出目录")
    parser.add_argument("--mode", type=str, choices=["batch", "per_step"], default="per_step",
                        help="分析模式：batch(一次性分析全部步骤) 或 per_step(逐步累计分析)。默认 per_step。")

    args = parser.parse_args()

    def read_jsonl_range(file_path: str, start_idx: int, stop_idx: int) -> List[dict]:
        items: List[dict] = []
        with open(file_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i < start_idx:
                    continue
                if i >= stop_idx:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    # 跳过损坏行
                    continue
                if "idx" not in obj:
                    obj["idx"] = i
                items.append(obj)
        return items

    start_idx = int(args.resume)
    stop_idx = int(args.stop_at)
    pos_file = args.positive_file
    neg_file = args.negative_file
    out_dir = args.output_dir

    os.makedirs(out_dir, exist_ok=True)
    pos_out = os.path.join(out_dir, "positive_explanations.jsonl")
    neg_out = os.path.join(out_dir, "negative_explanations.jsonl")
    log_root = os.path.join(out_dir, "log")

    # 若从0开始则重写文件，否则续写
    pos_mode = "w" if start_idx == 0 else "a"
    neg_mode = "w" if start_idx == 0 else "a"

    model = SafeDeepseekModel()

    print("================ RUN CONFIG ================")
    print(f"Range: [{start_idx}, {stop_idx})")
    print(f"Positive file: {pos_file}")
    print(f"Negative file: {neg_file}")
    print(f"Output dir: {out_dir}")
    print("============================================\n")

    # 处理正样本
    positives = read_jsonl_range(pos_file, start_idx, stop_idx)
    with open(pos_out, pos_mode, encoding="utf-8") as fpos:
        for sample in positives:
            try:
                res = analyze_sample(
                    sample, model, is_positive=True, log_dir=log_root, mode=args.mode)
            except Exception as e:
                res = {"idx": sample.get("idx"), "error": str(e)}
            fpos.write(json.dumps(res, ensure_ascii=False) + "\n")
            fpos.flush()

    # 处理负样本
    negatives = read_jsonl_range(neg_file, start_idx, stop_idx)
    with open(neg_out, neg_mode, encoding="utf-8") as fneg:
        for sample in negatives:
            try:
                res = analyze_sample(
                    sample, model, is_positive=False, log_dir=log_root, mode=args.mode)
            except Exception as e:
                res = {"idx": sample.get("idx"), "error": str(e)}
            fneg.write(json.dumps(res, ensure_ascii=False) + "\n")
            fneg.flush()

    print(f"\n{'='*80}")
    print("所有样本处理完成！")
    print(f"正样本结果(JSONL，每条一行): {pos_out}")
    print(f"负样本结果(JSONL，每条一行): {neg_out}")
    print(f"日志目录: {log_root} (each sample -> <idx>.txt)")
    print(f"{'='*80}")
