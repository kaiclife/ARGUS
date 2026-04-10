"""
基于检索结果调用 OpenRouter 的 Gemini 3.1 Pro 做最终回答。

复用 docvqa_retrieval_api.py 的检索融合、OCR 拼接、图片压缩与多进程落盘逻辑，
仅切换为 OpenRouter 的 OpenAI-compatible 接口，并参考 call_openrouter_demo.py
启用 Gemini reasoning。

使用示例：
    PYTHONPATH=. python -u src/longdoc/docvqa_retrieval_api_openrouter.py \
        --input_path data/test.parquet \
        --retrieval_path outputs/retrieval_topk/results_chunk_bm25.jsonl \
        --ocr_dir ocr_results \
        --output outputs/docvqa_retrieval_api_openrouter/results_google_v3.jsonl \

    PYTHONPATH=. python -u src/longdoc/docvqa_retrieval_api_openrouter.py \
        --input_path data/test.parquet \
        --retrieval_path outputs/retrieval_topk/results_chunk_bm25.jsonl \
        --ocr_dir ocr_results \
        --output outputs/docvqa_retrieval_api_openrouter/results_gamma_31B.jsonl \
        --model google/gemma-4-31b-it
        

    PYTHONPATH=. python -u src/longdoc/docvqa_retrieval_api_openrouter.py \
        --input_path data/test.parquet \
        --retrieval_path outputs/retrieval_topk/results.jsonl \
        --ocr_dir ocr_results \
        --output outputs/docvqa_retrieval_api_openrouter/results_qwen3.6.jsonl \
        --model qwen/qwen3.6-plus:free       
        
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List

from openai import BadRequestError

from src.longdoc.docvqa_retrieval_api import (
    ANSWER_MODEL_EXCLUDE_OCR_CATEGORIES as BASE_ANSWER_MODEL_EXCLUDE_OCR_CATEGORIES,
    DEFAULT_ANSWER_JPEG_QUALITY,
    FULL_DOCUMENT_CATEGORIES as BASE_FULL_DOCUMENT_CATEGORIES,
    RETRIEVAL_FUSION_CATEGORIES as BASE_RETRIEVAL_FUSION_CATEGORIES,
    MAX_DATA_URI_ITEM_BYTES,
    MIN_ANSWER_JPEG_QUALITY,
    RETRY_ANSWER_MAX_PIXELS,
    RetrievalAnswerProcessor,
    build_submission_rows,
    clip_text,
    extract_final_answer,
    load_answer_topk_by_category,
    load_parquet_samples,
    load_retrieval_results,
)

RETRIEVAL_FUSION_CATEGORIES = set(BASE_RETRIEVAL_FUSION_CATEGORIES)
FULL_DOCUMENT_CATEGORIES = set(BASE_FULL_DOCUMENT_CATEGORIES)
ANSWER_MODEL_EXCLUDE_OCR_CATEGORIES = set(BASE_ANSWER_MODEL_EXCLUDE_OCR_CATEGORIES)
GEMINI_RETRIEVAL_TOPK = 10
DEFAULT_UNKNOWN_RETRY_RETRIEVAL_TOPK = 20
UNKNOWN_RETRY_NOTE = (
    "Unknown Retry Note:\n"
    "Re-check the provided evidence carefully before using Unknown.\n"
    "If the answer is visible or can be obtained by counting, matching, or navigating across the provided pages,\n"
    "return the single best-supported exact answer.\n"
    "Use Unknown only when the required evidence is genuinely absent or unreadable in the provided pages."
)


def resolve_context_strategy(sample: Dict) -> str:
    doc_category = str(sample.get("doc_category") or "")
    if doc_category in FULL_DOCUMENT_CATEGORIES:
        return "full_document"
    if doc_category in RETRIEVAL_FUSION_CATEGORIES:
        return "retrieval_fusion"
    return "retrieval_fusion"


def should_include_ocr_in_answer(sample: Dict) -> bool:
    doc_category = str(sample.get("doc_category") or "")
    return doc_category not in ANSWER_MODEL_EXCLUDE_OCR_CATEGORIES


def normalize_message_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                text = item
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content") or ""
            else:
                text = getattr(item, "text", "") or getattr(item, "content", "")
                if not text:
                    text = str(item)
            text = str(text).strip()
            if text:
                parts.append(text)
        return "\n".join(parts).strip()
    return str(content).strip()


def to_jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return to_jsonable(value.model_dump())
    if isinstance(value, dict):
        return {key: to_jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def get_object_field(value: Any, field: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(field, default)
    return getattr(value, field, default)


def summarize_response_payload(payload: Any, max_chars: int = 1500) -> str:
    if payload in (None, "", [], {}):
        return "<empty>"

    try:
        normalized = to_jsonable(payload)
        if isinstance(normalized, str):
            text = normalized.strip()
        else:
            text = json.dumps(normalized, ensure_ascii=False)
    except TypeError:
        text = str(payload).strip()

    return clip_text(text or "<empty>", max_chars)


def normalize_reasoning_details(reasoning_details: Any) -> str:
    if reasoning_details in (None, "", []):
        return ""

    try:
        normalized = to_jsonable(reasoning_details)
        if isinstance(normalized, str):
            return normalized.strip()
        return json.dumps(normalized, ensure_ascii=False)
    except TypeError:
        return str(reasoning_details).strip()


def trim_retrieval_item_for_gemini(
    retrieval_item: Dict | None,
    topk: int = GEMINI_RETRIEVAL_TOPK,
) -> Dict | None:
    if retrieval_item is None:
        return None

    topk = max(1, int(topk))
    trimmed = dict(retrieval_item)
    trimmed["bm25_topk"] = list((retrieval_item.get("bm25_topk") or [])[:topk])
    trimmed["image_topk"] = list((retrieval_item.get("image_topk") or [])[:topk])
    return trimmed


def count_unique_retrieval_pages(retrieval_item: Dict | None) -> int:
    if retrieval_item is None:
        return 0

    page_indices = set()
    for item in retrieval_item.get("bm25_topk", []):
        page_indices.add(int(item["page_index"]))
    for item in retrieval_item.get("image_topk", []):
        page_indices.add(int(item["page_index"]))
    return len(page_indices)


def is_unknown_answer(answer_text: str | None) -> bool:
    normalized = str(answer_text or "").strip().strip(".").lower()
    return normalized in {"", "unknown", "none", "n/a"}


def append_unknown_retry_instruction(messages: List[Dict]) -> List[Dict]:
    patched_messages: List[Dict] = []
    appended = False

    for message in messages:
        if message.get("role") != "user" or appended:
            patched_messages.append(message)
            continue

        patched_message = dict(message)
        content = list(message.get("content") or [])
        content.append(
            {
                "type": "text",
                "text": UNKNOWN_RETRY_NOTE,
            }
        )
        patched_message["content"] = content
        patched_messages.append(patched_message)
        appended = True

    return patched_messages


class OpenRouterRetrievalAnswerProcessor(RetrievalAnswerProcessor):
    def build_messages(
        self,
        sample: Dict,
        retrieval_item: Dict | None,
        image_quality: int = DEFAULT_ANSWER_JPEG_QUALITY,
        image_max_pixels: int | None = None,
        rescue_mode: bool = False,
    ) -> List[Dict]:
        # Align retrieval_fusion context selection with the baseline pipeline:
        # use the full retrieval pool, run RRF over all candidates, then apply
        # answer_topk / answer_topk_by_category / default max(10, unique pages).
        messages = super().build_messages(
            sample,
            retrieval_item,
            image_quality=image_quality,
            image_max_pixels=image_max_pixels,
        )
        return append_unknown_retry_instruction(messages) if rescue_mode else messages

    def call_qwen_api(self, messages: List[Dict], enable_thinking: bool | None = None) -> Dict:
        if enable_thinking is None:
            enable_thinking = self.enable_thinking

        request_kwargs = {
            "model": self.model,
            "messages": messages,
            # "temperature": self.args.temperature,
            "max_tokens": self.args.max_tokens,
            "max_completion_tokens": self.args.max_completion_tokens,
        }
        if enable_thinking:
            request_kwargs["extra_body"] = {"reasoning": {"enabled": True}}

        response = self.get_client().chat.completions.create(**request_kwargs)
        response_error = get_object_field(response, "error")
        if response_error:
            raise RuntimeError(
                "OpenRouter returned an error payload: "
                f"{summarize_response_payload(response_error)}"
            )

        choices = get_object_field(response, "choices")
        if not choices:
            raise RuntimeError(
                "OpenRouter returned no choices. "
                f"response={summarize_response_payload(response)}"
            )

        choice = choices[0]
        message = get_object_field(choice, "message")
        if message is None:
            raise RuntimeError(
                "OpenRouter returned a choice without a message. "
                f"choice={summarize_response_payload(choice)}"
            )

        reasoning_content = get_object_field(message, "reasoning_content", "") or ""
        reasoning_details = get_object_field(message, "reasoning_details", None)
        answer_content = normalize_message_content(get_object_field(message, "content"))
        finish_reason = get_object_field(choice, "finish_reason")
        thinking_output = str(reasoning_content).strip()

        if not thinking_output:
            thinking_output = normalize_reasoning_details(reasoning_details)
        if not answer_content and thinking_output:
            answer_content = thinking_output

        return {
            "thinking": thinking_output,
            "answer": answer_content,
            "finish_reason": finish_reason,
        }

    @staticmethod
    def combine_response_text(response: Dict) -> str:
        return (response.get("answer") or response.get("thinking") or "").strip()

    def run_openrouter_attempt(
        self,
        task: Dict,
        retrieval_item: Dict | None,
        rescue_mode: bool = False,
        enable_thinking: bool | None = None,
    ) -> tuple[Dict, int, int | None]:
        image_quality = DEFAULT_ANSWER_JPEG_QUALITY
        image_max_pixels = None

        while True:
            messages = self.build_messages(
                task,
                retrieval_item,
                image_quality=image_quality,
                image_max_pixels=image_max_pixels,
                rescue_mode=rescue_mode,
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
                        f"API payload too large for sample id={task['id']}, "
                        "retrying with "
                        f"image_quality={max(MIN_ANSWER_JPEG_QUALITY, image_quality - 10)}, "
                        f"image_max_pixels={next_image_max_pixels}"
                    )
                    image_quality = max(MIN_ANSWER_JPEG_QUALITY, image_quality - 10)
                    image_max_pixels = next_image_max_pixels
                    continue
                raise

    def process_task(self, task: Dict):
        if task.get("response") and task.get("status") == "success":
            return self.return_output(True, task)

        retrieval_item = self.retrieval_results.get(task["id"])
        response, image_quality, image_max_pixels = self.run_openrouter_attempt(
            task,
            retrieval_item,
            rescue_mode=False,
            enable_thinking=self.enable_thinking,
        )

        if response["finish_reason"] != "stop":
            print(
                f"Incomplete response\nfinish_reason: {response['finish_reason']}, retrying..."
            )
            return self.return_output(False, task)

        combined_answer = self.combine_response_text(response)
        final_answer = extract_final_answer(combined_answer)
        task["unknown_retry_used"] = False

        should_retry_unknown = (
            not getattr(self.args, "disable_unknown_retry", False)
            and is_unknown_answer(final_answer)
        )
        if should_retry_unknown:
            print(
                f"Retrying Unknown answer for sample id={task['id']} "
                "with the same RRF-selected pages and reasoning disabled"
            )
            retry_response, retry_image_quality, retry_image_max_pixels = self.run_openrouter_attempt(
                task,
                retrieval_item,
                rescue_mode=True,
                enable_thinking=False,
            )
            task["unknown_retry_finish_reason"] = retry_response.get("finish_reason")

            if retry_response["finish_reason"] == "stop":
                retry_combined_answer = self.combine_response_text(retry_response)
                retry_final_answer = extract_final_answer(retry_combined_answer)
                task["unknown_retry_full_answer"] = retry_combined_answer

                if not is_unknown_answer(retry_final_answer):
                    response = retry_response
                    combined_answer = retry_combined_answer
                    final_answer = retry_final_answer
                    image_quality = retry_image_quality
                    image_max_pixels = retry_image_max_pixels
                    task["unknown_retry_used"] = True

        task["full_answer"] = combined_answer
        task["thinking"] = response.get("thinking", "")
        task["status"] = "success"
        task["answer"] = final_answer
        task["context_strategy"] = resolve_context_strategy(task)
        task["finish_reason"] = response.get("finish_reason")
        task["image_quality"] = image_quality
        task["image_max_pixels"] = image_max_pixels
        task["retrieval"] = retrieval_item
        task.pop("document", None)

        return self.return_output(True, task)


if __name__ == "__main__":
    parser = OpenRouterRetrievalAnswerProcessor.get_parser()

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
        default="outputs/docvqa_retrieval_api_openrouter/results.jsonl",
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

    args = parser.parse_args()
    args.base_urls = [args.base_url]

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

    processor = OpenRouterRetrievalAnswerProcessor(args, retrieval_results=retrieval_results)

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    results = processor(samples)
    results_answer = build_submission_rows(samples, results)

    json_path = args.output.replace(".jsonl", ".json")
    with open(json_path, "w", encoding="utf-8") as fout:
        json.dump(results_answer, fout, ensure_ascii=False, indent=4)
