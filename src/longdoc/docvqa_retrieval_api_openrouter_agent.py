"""
基于检索结果调用 OpenRouter 模型做最终回答，并为少页但视觉复杂的文档增加 agent 模式。

在 `docvqa_retrieval_api_openrouter.py` 的基础上保留：
1. retrieval_fusion / full_document 的上下文选择。
2. OCR 拼接、图片压缩、Unknown 重试、多进程落盘。
3. OpenRouter 的 OpenAI-compatible 接口与 reasoning 开关。

新增：
1. 对 `Comics / Maps / Science Poster` 这类视觉复杂且页数较少的文档启用两阶段 agent：
   - 阶段 1：先做视觉证据定位与页面级摘要。
   - 阶段 2：再基于原图 + agent 摘要生成最终答案。
2. 若 agent 阶段输出不完整，则自动回退到标准单轮回答路径。

使用示例：
    PYTHONPATH=. python -u src/longdoc/docvqa_retrieval_api_openrouter_agent.py \
        --input_path data/test.parquet \
        --retrieval_path outputs/retrieval_topk/results_chunk_bm25.jsonl \
        --ocr_dir ocr_results \
        --output outputs/docvqa_retrieval_api_openrouter_agent/results.jsonl
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List

from openai import BadRequestError

from src.DocVQA.eval_utils import get_evaluation_prompt
from src.longdoc.docvqa_retrieval_api import (
    build_full_document_pages,
    encode_answer_image_to_data_url,
    load_ocr_text,
    merge_retrieval_pages,
    resolve_answer_topk,
)
from src.longdoc.docvqa_retrieval_api_openrouter import (
    DEFAULT_ANSWER_JPEG_QUALITY,
    DEFAULT_UNKNOWN_RETRY_RETRIEVAL_TOPK,
    MAX_DATA_URI_ITEM_BYTES,
    MIN_ANSWER_JPEG_QUALITY,
    OpenRouterRetrievalAnswerProcessor,
    RETRY_ANSWER_MAX_PIXELS,
    append_unknown_retry_instruction,
    build_submission_rows,
    clip_text,
    extract_final_answer,
    is_unknown_answer,
    load_answer_topk_by_category,
    load_parquet_samples,
    load_retrieval_results,
    resolve_context_strategy,
    should_include_ocr_in_answer,
)


DEFAULT_AGENT_MODE_CATEGORIES = {"infographics", "maps", "science_poster"}
DEFAULT_AGENT_MAX_PAGES = 6
DEFAULT_AGENT_ANALYSIS_MAX_CHARS = 6000
AGENT_ANALYSIS_SYSTEM_PROMPT = (
    "You are a document investigation agent for visually dense documents. "
    "Your job is to locate evidence, not to produce the final formatted answer yet. "
    "Inspect every provided page carefully, especially panels, arrows, legends, captions, "
    "labels, map markers, callouts, tables, and small text. "
    "If OCR is provided, use it only as auxiliary evidence and verify it against the image. "
    "Return JSON only."
)


def parse_category_set(raw_value: str | None) -> set[str]:
    if not raw_value:
        return set()
    return {item.strip().lower() for item in raw_value.split(",") if item.strip()}


def strip_markdown_code_fence(text: str) -> str:
    stripped = (text or "").strip()
    if not stripped.startswith("```"):
        return stripped

    lines = stripped.splitlines()
    if not lines:
        return stripped

    if lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def parse_json_object_from_text(text: str) -> Dict[str, Any] | None:
    cleaned = strip_markdown_code_fence(text)
    if not cleaned:
        return None

    candidates = [cleaned]
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        candidates.append(match.group(0))

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return None


def extract_agent_candidate_pages(text: str, total_pages: int) -> List[int]:
    parsed = parse_json_object_from_text(text)
    if not parsed:
        return []

    page_values: List[Any] = []
    direct_pages = parsed.get("candidate_pages")
    if isinstance(direct_pages, list):
        page_values.extend(direct_pages)

    if not page_values:
        for key in ("evidence", "pages", "relevant_pages"):
            items = parsed.get(key)
            if not isinstance(items, list):
                continue
            for item in items:
                if isinstance(item, dict) and item.get("page_index") is not None:
                    page_values.append(item["page_index"])
                elif isinstance(item, int):
                    page_values.append(item)

    normalized_pages = []
    seen = set()
    for value in page_values:
        try:
            page_index = int(value)
        except (TypeError, ValueError):
            continue
        if 1 <= page_index <= total_pages and page_index not in seen:
            seen.add(page_index)
            normalized_pages.append(page_index)
    return normalized_pages


class OpenRouterAgentRetrievalAnswerProcessor(OpenRouterRetrievalAnswerProcessor):
    def should_use_agent_mode(self, sample: Dict) -> bool:
        if getattr(self.args, "disable_agent_mode", False):
            return False

        if resolve_context_strategy(sample) != "full_document":
            return False

        doc_category = str(sample.get("doc_category") or "").lower()
        if doc_category not in getattr(self.args, "agent_categories_set", set()):
            return False

        total_pages = len(sample.get("document") or [])
        max_pages = int(getattr(self.args, "agent_max_pages", DEFAULT_AGENT_MAX_PAGES) or 0)
        if max_pages > 0 and total_pages > max_pages:
            return False

        return True

    def resolve_context_bundle(
        self,
        sample: Dict,
        retrieval_item: Dict | None,
    ) -> tuple[str, bool, List[Dict], int | None]:
        context_strategy = resolve_context_strategy(sample)
        include_ocr = should_include_ocr_in_answer(sample)

        if context_strategy == "full_document":
            context_pages = build_full_document_pages(sample)
            ocr_max_chars = None
        else:
            if retrieval_item is None:
                raise KeyError(f"Missing retrieval result for sample id={sample['id']}")

            answer_topk = resolve_answer_topk(
                sample,
                self.args,
                retrieval_item=retrieval_item,
            )
            context_pages = merge_retrieval_pages(
                retrieval_item=retrieval_item,
                answer_topk=answer_topk,
                bm25_weight=self.args.bm25_weight,
                image_weight=self.args.image_weight,
                rrf_k=self.args.rrf_k,
            )
            ocr_max_chars = self.args.ocr_chars_per_page

        return context_strategy, include_ocr, context_pages, ocr_max_chars

    @staticmethod
    def filter_context_pages(
        context_pages: List[Dict],
        candidate_pages: List[int] | None,
    ) -> List[Dict]:
        if not candidate_pages:
            return context_pages
        candidate_page_set = {int(page_index) for page_index in candidate_pages}
        filtered = [page for page in context_pages if int(page["page_index"]) in candidate_page_set]
        return filtered or context_pages

    def build_visual_context_messages(
        self,
        sample: Dict,
        retrieval_item: Dict | None,
        *,
        system_prompt: str,
        instruction_text: str,
        closing_text: str,
        image_quality: int = DEFAULT_ANSWER_JPEG_QUALITY,
        image_max_pixels: int | None = None,
        rescue_mode: bool = False,
        agent_summary: str | None = None,
        candidate_pages: List[int] | None = None,
        narrow_to_candidate_pages: bool = False,
    ) -> List[Dict]:
        context_strategy, include_ocr, context_pages, ocr_max_chars = self.resolve_context_bundle(
            sample,
            retrieval_item,
        )
        if narrow_to_candidate_pages:
            context_pages = self.filter_context_pages(context_pages, candidate_pages)

        total_pages = len(sample["document"])
        content = [
            {
                "type": "text",
                "text": (
                    instruction_text
                    + "\n\n"
                    + f"Context Strategy: {context_strategy}\n"
                    + f"Document Category: {sample.get('doc_category', 'unknown')}\n"
                    + f"Number of pages provided: {len(context_pages)}\n"
                    + f"Total pages in document: {total_pages}\n"
                    + f"Question: {sample['question']}"
                ),
            }
        ]

        if agent_summary:
            content.append(
                {
                    "type": "text",
                    "text": (
                        "Agent Evidence Summary:\n"
                        f"{clip_text(agent_summary, getattr(self.args, 'agent_analysis_max_chars', DEFAULT_AGENT_ANALYSIS_MAX_CHARS))}"
                    ),
                }
            )

        selected_pages = []
        for page in context_pages:
            page_index = int(page["page_index"])
            if page_index < 1 or page_index > len(sample["document"]):
                continue

            image_bytes = sample["document"][page_index - 1]
            selected_pages.append(
                {
                    "page_index": page_index,
                    "fusion_score": page.get("fusion_score"),
                    "sources": page.get("sources") or {},
                }
            )

            page_header = f"Document Page {page_index} of {total_pages}"
            if context_strategy == "retrieval_fusion":
                evidence_parts = []
                sources = page.get("sources") or {}
                bm25_source = sources.get("bm25") or {}
                image_source = sources.get("image") or {}
                if bm25_source.get("rank") is not None:
                    evidence_parts.append(f"bm25_rank={bm25_source['rank']}")
                if image_source.get("rank") is not None:
                    evidence_parts.append(f"image_rank={image_source['rank']}")
                if evidence_parts:
                    page_header += " [" + ", ".join(evidence_parts) + "]"

            content.append({"type": "text", "text": page_header})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": encode_answer_image_to_data_url(
                            image_bytes,
                            jpeg_quality=image_quality,
                            max_pixels=image_max_pixels,
                            max_data_uri_bytes=self.args.answer_image_max_data_uri_bytes,
                            min_jpeg_quality=self.args.answer_image_min_quality,
                        ),
                    },
                }
            )

            if include_ocr:
                ocr_text = load_ocr_text(
                    ocr_dir=self.args.ocr_dir,
                    doc_id=sample["doc_id"],
                    page_index=page_index,
                    max_chars=ocr_max_chars,
                )
                content.append(
                    {
                        "type": "text",
                        "text": f"OCR Markdown for Page {page_index}:\n{ocr_text if ocr_text else '[EMPTY OCR]'}",
                    }
                )

        content.append({"type": "text", "text": closing_text})
        sample["selected_pages"] = selected_pages

        messages = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": content,
            },
        ]
        return append_unknown_retry_instruction(messages) if rescue_mode else messages

    def build_agent_analysis_messages(
        self,
        sample: Dict,
        retrieval_item: Dict | None,
        image_quality: int = DEFAULT_ANSWER_JPEG_QUALITY,
        image_max_pixels: int | None = None,
    ) -> List[Dict]:
        include_ocr = should_include_ocr_in_answer(sample)
        if include_ocr:
            instruction_text = (
                "You are given a visually dense document and a question.\n"
                "Do not produce the final answer yet.\n"
                "Inspect every page image and use OCR only as auxiliary evidence.\n"
                "Locate the most relevant pages, regions, labels, arrows, legends, captions, map markers, panels, or small text."
            )
        else:
            instruction_text = (
                "You are given a visually dense document and a question.\n"
                "Do not produce the final answer yet.\n"
                "Inspect every page image carefully and locate the most relevant pages, regions, labels, arrows, legends, captions, map markers, panels, or small text."
            )

        closing_text = (
            "Return JSON only with this schema:\n"
            "{\n"
            '  "candidate_pages": [1],\n'
            '  "candidate_answer": "best current guess or Unknown",\n'
            '  "evidence": [\n'
            '    {"page_index": 1, "observation": "what is visible", "supports_answer": "how it helps"}\n'
            "  ],\n"
            '  "notes": "brief caveats or conflicts"\n'
            "}\n"
            "Use concise strings. Keep candidate_pages ordered and deduplicated."
        )

        return self.build_visual_context_messages(
            sample,
            retrieval_item,
            system_prompt=AGENT_ANALYSIS_SYSTEM_PROMPT,
            instruction_text=instruction_text,
            closing_text=closing_text,
            image_quality=image_quality,
            image_max_pixels=image_max_pixels,
        )

    def build_agent_final_messages(
        self,
        sample: Dict,
        retrieval_item: Dict | None,
        *,
        agent_summary: str,
        candidate_pages: List[int] | None,
        narrow_to_candidate_pages: bool,
        image_quality: int = DEFAULT_ANSWER_JPEG_QUALITY,
        image_max_pixels: int | None = None,
        rescue_mode: bool = False,
    ) -> List[Dict]:
        include_ocr = should_include_ocr_in_answer(sample)
        if include_ocr:
            instruction_text = (
                "You are given a question, document page images, OCR, and an agent-produced evidence summary.\n"
                "Use the summary only as a navigation hint.\n"
                "Verify all claims against the original page images and OCR before answering.\n"
                "If OCR or the summary conflicts with the image, trust the image."
            )
        else:
            instruction_text = (
                "You are given a question, document page images, and an agent-produced evidence summary.\n"
                "Use the summary only as a navigation hint.\n"
                "Verify all claims against the original page images before answering."
            )

        if narrow_to_candidate_pages and candidate_pages:
            closing_text = (
                "Answer the question strictly following the system instruction. "
                "Focus on the provided candidate pages first, but only answer Unknown if the evidence is still genuinely absent."
            )
        else:
            closing_text = (
                "Answer the question strictly following the system instruction. "
                "Use the agent summary as a hint, but verify against the provided pages."
            )

        return self.build_visual_context_messages(
            sample,
            retrieval_item,
            system_prompt=get_evaluation_prompt(),
            instruction_text=instruction_text,
            closing_text=closing_text,
            image_quality=image_quality,
            image_max_pixels=image_max_pixels,
            rescue_mode=rescue_mode,
            agent_summary=agent_summary,
            candidate_pages=candidate_pages,
            narrow_to_candidate_pages=narrow_to_candidate_pages,
        )

    def run_openrouter_attempt_with_builder(
        self,
        task: Dict,
        stage_name: str,
        build_messages_fn,
        enable_thinking: bool | None = None,
    ) -> tuple[Dict, int, int | None]:
        image_quality = DEFAULT_ANSWER_JPEG_QUALITY
        image_max_pixels = None

        while True:
            messages = build_messages_fn(
                image_quality=image_quality,
                image_max_pixels=image_max_pixels,
            )
            try:
                response = self.call_qwen_api(messages, enable_thinking=enable_thinking)
                return response, image_quality, image_max_pixels
            except BadRequestError as exc:
                if self.is_payload_too_large_bad_request(exc):
                    next_image_max_pixels = (
                        RETRY_ANSWER_MAX_PIXELS
                        if image_max_pixels is None
                        else max(image_max_pixels // 2, 4_000_000)
                    )
                    if image_max_pixels == next_image_max_pixels:
                        raise
                    print(
                        f"API payload too large for sample id={task['id']} at {stage_name}, "
                        "retrying with "
                        f"image_quality={max(MIN_ANSWER_JPEG_QUALITY, image_quality - 10)}, "
                        f"image_max_pixels={next_image_max_pixels}"
                    )
                    image_quality = max(MIN_ANSWER_JPEG_QUALITY, image_quality - 10)
                    image_max_pixels = next_image_max_pixels
                    continue
                raise

    def run_standard_task(self, task: Dict, pipeline_mode: str) -> Any:
        result = super().process_task(task)
        if result.success and isinstance(result.output, dict):
            result.output["pipeline_mode"] = pipeline_mode
            result.output["agent_mode_used"] = False
        return result

    def process_agent_task(self, task: Dict, retrieval_item: Dict | None):
        analysis_response, analysis_image_quality, analysis_image_max_pixels = (
            self.run_openrouter_attempt_with_builder(
                task,
                stage_name="agent_analysis",
                build_messages_fn=lambda image_quality, image_max_pixels: self.build_agent_analysis_messages(
                    task,
                    retrieval_item,
                    image_quality=image_quality,
                    image_max_pixels=image_max_pixels,
                ),
                enable_thinking=self.enable_thinking,
            )
        )
        if analysis_response["finish_reason"] != "stop":
            print(
                f"Incomplete agent analysis response for sample id={task['id']}, "
                "falling back to standard pipeline."
            )
            return self.run_standard_task(task, pipeline_mode="agent_fallback_standard")

        agent_analysis = self.combine_response_text(analysis_response)
        candidate_pages = extract_agent_candidate_pages(
            agent_analysis,
            total_pages=len(task.get("document") or []),
        )
        narrow_to_candidate_pages = bool(
            candidate_pages and not getattr(self.args, "agent_disable_candidate_page_focus", False)
        )

        final_response, final_image_quality, final_image_max_pixels = (
            self.run_openrouter_attempt_with_builder(
                task,
                stage_name="agent_final",
                build_messages_fn=lambda image_quality, image_max_pixels: self.build_agent_final_messages(
                    task,
                    retrieval_item,
                    agent_summary=agent_analysis,
                    candidate_pages=candidate_pages,
                    narrow_to_candidate_pages=narrow_to_candidate_pages,
                    image_quality=image_quality,
                    image_max_pixels=image_max_pixels,
                    rescue_mode=False,
                ),
                enable_thinking=self.enable_thinking,
            )
        )
        if final_response["finish_reason"] != "stop":
            print(
                f"Incomplete agent final response for sample id={task['id']}, "
                "falling back to standard pipeline."
            )
            return self.run_standard_task(task, pipeline_mode="agent_fallback_standard")

        combined_answer = self.combine_response_text(final_response)
        final_answer = extract_final_answer(combined_answer)
        task["unknown_retry_used"] = False

        should_retry_unknown = (
            not getattr(self.args, "disable_unknown_retry", False)
            and is_unknown_answer(final_answer)
        )
        if should_retry_unknown:
            print(
                f"Retrying Unknown answer for sample id={task['id']} "
                "with full provided pages and reasoning disabled"
            )
            retry_response, retry_image_quality, retry_image_max_pixels = (
                self.run_openrouter_attempt_with_builder(
                    task,
                    stage_name="agent_final_unknown_retry",
                    build_messages_fn=lambda image_quality, image_max_pixels: self.build_agent_final_messages(
                        task,
                        retrieval_item,
                        agent_summary=agent_analysis,
                        candidate_pages=None,
                        narrow_to_candidate_pages=False,
                        image_quality=image_quality,
                        image_max_pixels=image_max_pixels,
                        rescue_mode=True,
                    ),
                    enable_thinking=False,
                )
            )
            task["unknown_retry_finish_reason"] = retry_response.get("finish_reason")

            if retry_response["finish_reason"] == "stop":
                retry_combined_answer = self.combine_response_text(retry_response)
                retry_final_answer = extract_final_answer(retry_combined_answer)
                task["unknown_retry_full_answer"] = retry_combined_answer

                if not is_unknown_answer(retry_final_answer):
                    final_response = retry_response
                    combined_answer = retry_combined_answer
                    final_answer = retry_final_answer
                    final_image_quality = retry_image_quality
                    final_image_max_pixels = retry_image_max_pixels
                    task["unknown_retry_used"] = True

        task["full_answer"] = combined_answer
        task["thinking"] = final_response.get("thinking", "")
        task["status"] = "success"
        task["answer"] = final_answer
        task["context_strategy"] = resolve_context_strategy(task)
        task["finish_reason"] = final_response.get("finish_reason")
        task["image_quality"] = final_image_quality
        task["image_max_pixels"] = final_image_max_pixels
        task["retrieval"] = retrieval_item
        task["pipeline_mode"] = "agent"
        task["agent_mode_used"] = True
        task["agent_analysis"] = agent_analysis
        task["agent_candidate_pages"] = candidate_pages
        task["agent_analysis_finish_reason"] = analysis_response.get("finish_reason")
        task["agent_analysis_thinking"] = analysis_response.get("thinking", "")
        task["agent_analysis_image_quality"] = analysis_image_quality
        task["agent_analysis_image_max_pixels"] = analysis_image_max_pixels
        task.pop("document", None)

        return self.return_output(True, task)

    def process_task(self, task: Dict):
        if task.get("response") and task.get("status") == "success":
            return self.return_output(True, task)

        retrieval_item = self.retrieval_results.get(task["id"])
        if not self.should_use_agent_mode(task):
            return self.run_standard_task(task, pipeline_mode="standard")

        return self.process_agent_task(task, retrieval_item)


if __name__ == "__main__":
    parser = OpenRouterAgentRetrievalAnswerProcessor.get_parser()

    parser.add_argument("--input_path", type=str, default="./data/val.parquet")
    parser.add_argument(
        "--retrieval_path",
        type=str,
        default="outputs/retrieval_topk/results.jsonl",
        help="Hybrid retrieval results. Required when selected samples use retrieval_fusion strategy.",
    )
    parser.add_argument("--ocr_dir", type=str, default="ocr_results")
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/docvqa_retrieval_api_openrouter_agent/results.jsonl",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=str(os.getenv("OPENROUTER_API_KEY")),
        help="OpenRouter API Key，默认读取环境变量 OPENROUTER_API_KEY",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default="https://openrouter.ai/api/v1",
        help="OpenRouter OpenAI-compatible base URL",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="google/gemini-3.1-pro-preview",
        help="OpenRouter model name",
    )
    parser.add_argument("--load_balance_strategy", type=str, default="random")
    parser.add_argument("--per_url_concurrency", type=str, default="1")
    parser.add_argument(
        "--answer_topk",
        type=int,
        default=None,
        help=(
            "Override number of retrieved pages to send for retrieval_fusion. "
            "If omitted, defaults to max(10, merged_retrieval_candidate_count)."
        ),
    )
    parser.add_argument(
        "--answer_topk_by_category",
        type=str,
        default=None,
        help=(
            "JSON string or JSON file path for per-doc-category answer_topk, "
            'e.g. \'{"maps":2,"science_paper":6,"_default":4}\''
        ),
    )
    parser.add_argument(
        "--ocr_chars_per_page",
        type=int,
        default=0,
        help="OCR markdown length budget per page. Default 0 means use full OCR text.",
    )
    parser.add_argument("--bm25_weight", type=float, default=1.0)
    parser.add_argument("--image_weight", type=float, default=1.0)
    parser.add_argument("--rrf_k", type=int, default=60)
    parser.add_argument("--doc_id", type=str, default=None)
    parser.add_argument("--question_id", type=str, default=None)
    parser.add_argument("--max_tokens", type=int, default=None)
    parser.add_argument("--max_completion_tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument(
        "--thinking_budget",
        type=int,
        default=None,
        help="Reserved for compatibility. OpenRouter call currently only toggles reasoning enabled/disabled.",
    )
    parser.add_argument("--disable_thinking", action="store_true", default=False)
    parser.add_argument(
        "--disable_unknown_retry",
        action="store_true",
        default=False,
        help="Do not run a second OpenRouter call when the first final answer is Unknown.",
    )
    parser.add_argument(
        "--unknown_retry_retrieval_topk",
        type=int,
        default=DEFAULT_UNKNOWN_RETRY_RETRIEVAL_TOPK,
        help=(
            "Reserved for compatibility. retrieval_fusion now always uses the full retrieval "
            "pool before RRF fusion, so this flag no longer changes page selection."
        ),
    )
    parser.add_argument(
        "--answer_image_max_data_uri_bytes",
        type=int,
        default=MAX_DATA_URI_ITEM_BYTES,
        help="Hard limit for each image data-uri item sent to the API.",
    )
    parser.add_argument(
        "--answer_image_min_quality",
        type=int,
        default=MIN_ANSWER_JPEG_QUALITY,
        help="Lowest JPEG quality allowed when shrinking answer page images.",
    )
    parser.add_argument(
        "--disable_agent_mode",
        action="store_true",
        default=False,
        help="Disable the two-stage agent pipeline and always use the standard pipeline.",
    )
    parser.add_argument(
        "--agent_categories",
        type=str,
        default=",".join(sorted(DEFAULT_AGENT_MODE_CATEGORIES)),
        help=(
            "Comma-separated doc categories that may use the agent pipeline when they are full_document "
            "and satisfy --agent_max_pages."
        ),
    )
    parser.add_argument(
        "--agent_max_pages",
        type=int,
        default=DEFAULT_AGENT_MAX_PAGES,
        help="Only enable agent mode when the document page count is <= this value. Set 0 to disable the limit.",
    )
    parser.add_argument(
        "--agent_analysis_max_chars",
        type=int,
        default=DEFAULT_AGENT_ANALYSIS_MAX_CHARS,
        help="Maximum number of chars from the agent analysis summary to include in the final answering prompt.",
    )
    parser.add_argument(
        "--agent_disable_candidate_page_focus",
        action="store_true",
        default=False,
        help="Do not narrow the final answering stage to candidate pages extracted by the agent summary.",
    )

    args = parser.parse_args()
    args.base_urls = [args.base_url]
    args.agent_categories_set = parse_category_set(args.agent_categories)

    if not args.api_key:
        raise ValueError(
            "Missing OpenRouter API key. Please set OPENROUTER_API_KEY or pass --api_key."
        )

    args.answer_topk_by_category_map = load_answer_topk_by_category(
        args.answer_topk_by_category
    )

    print(f"Loading parquet data from {args.input_path}...")
    samples = load_parquet_samples(args.input_path)
    if args.doc_id:
        samples = [sample for sample in samples if sample["doc_id"] == args.doc_id]
    if args.question_id:
        samples = [sample for sample in samples if sample["question_id"] == args.question_id]
    print(f"Loaded {len(samples)} samples")

    needs_retrieval = any(
        resolve_context_strategy(sample) == "retrieval_fusion" for sample in samples
    )
    if needs_retrieval:
        print(f"Loading retrieval results from {args.retrieval_path}...")
        retrieval_results = load_retrieval_results(args.retrieval_path)
        print(f"Loaded {len(retrieval_results)} retrieval items")
    else:
        retrieval_results = {}
        print("Selected samples use full_document strategy only; skipping retrieval file load.")

    processor = OpenRouterAgentRetrievalAnswerProcessor(
        args,
        retrieval_results=retrieval_results,
    )

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    results = processor(samples)
    results_answer = build_submission_rows(samples, results)

    json_path = args.output.replace(".jsonl", ".json")
    with open(json_path, "w", encoding="utf-8") as fout:
        json.dump(results_answer, fout, ensure_ascii=False, indent=4)
