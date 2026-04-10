"""
基于检索结果调用 Qwen-VL 做最终回答。

流程：
1. 读取 parquet 样本。
2. 读取检索结果（bm25_topk + image_topk）。
3. 按文档类型决定回答上下文：
   - 长文档类型：用 BM25 + image embedding 融合检索，选 answer_topk 页。
   - 短文档但高复杂度类型：直接使用全文所有页面。
4. 将选中的页面原图 + 对应 OCR + question 发送给 Qwen-VL。

使用示例：
    PYTHONPATH=. python -u src/longdoc/docvqa_retrieval_api.py \
        --input_path data/test.parquet \
        --retrieval_path outputs/retrieval_topk/results_chunk_bm25.jsonl \
        --ocr_dir ocr_results \
        --output outputs/docvqa_retrieval_test/results_v5_8b.jsonl \
        --model qwen3-vl-8b-thinking --answer_topk 20
        --api_key $DASHSCOPE_API_KEY
"""

    # PYTHONPATH=. python -u src/longdoc/docvqa_retrieval_api.py \
    #     --input_path data/test.parquet \
    #     --retrieval_path outputs/retrieval_topk/results_chunk_bm25.jsonl \
    #     --ocr_dir ocr_results \
    #     --output outputs/docvqa_retrieval_test/results_v6_27b.jsonl \

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import re
import warnings
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from openai import BadRequestError, OpenAI
from PIL import Image

from src.DocVQA.eval_utils import get_evaluation_prompt
from src.libs import Processor


Image.MAX_IMAGE_PIXELS = None
warnings.simplefilter("ignore", Image.DecompressionBombWarning)


RETRIEVAL_FUSION_CATEGORIES = {
    "science_paper",
    "business_report",
    "slide",
    "comics" 
}
FULL_DOCUMENT_CATEGORIES = {
    "maps",
    "engineering_drawing",
    "infographics",
    "science_poster",  
    "comics" 
}
ANSWER_MODEL_EXCLUDE_OCR_CATEGORIES = {
    "comics",
    "engineering_drawing",
}
# ANSWER_MODEL_EXCLUDE_OCR_CATEGORIES = {
# }
DEFAULT_ANSWER_JPEG_QUALITY = 90
MIN_ANSWER_JPEG_QUALITY = 30
MAX_DATA_URI_ITEM_BYTES = 10 * 1024 * 1024
MAX_ANSWER_IMAGE_ENCODE_ATTEMPTS = 12
RETRY_ANSWER_MAX_PIXELS = 64_000_000


def load_parquet_samples(parquet_path: str) -> List[Dict]:
    df = pd.read_parquet(parquet_path)
    samples = []

    for _, row in df.iterrows():
        questions = row["questions"]
        answers = row["answers"]

        question_ids = questions["question_id"]
        question_list = questions["question"]
        answer_list = answers["answer"]

        for q_id, q_text, a_text in zip(question_ids, question_list, answer_list):
            samples.append(
                {
                    "id": f"{row['doc_id']}_{q_id}",
                    "doc_id": row["doc_id"],
                    "doc_category": row["doc_category"],
                    "question_id": q_id,
                    "question": q_text,
                    "answer_gt": a_text,
                    "document": [r["bytes"] for r in row["document"]],
                }
            )

    return samples


def load_retrieval_results(path: str) -> Dict[str, Dict]:
    results = {}
    with open(path, "r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if item.get("id"):
                results[item["id"]] = item
    return results


def build_submission_rows(samples: List[Dict], results: List[Dict]) -> List[Dict]:
    results_by_question_id = {item["question_id"]: item for item in results}
    submission_rows = []
    missing_question_ids = []

    for sample in samples:
        result = results_by_question_id.get(sample["question_id"])
        if result is None:
            missing_question_ids.append(sample["question_id"])
            submission_rows.append(
                {
                    "question_id": sample["question_id"],
                    "answer": "Unknown",
                    "full_answer": "FINAL ANSWER: Unknown",
                }
            )
            continue

        submission_rows.append(
            {
                "question_id": sample["question_id"],
                "answer": result.get("answer", "Unknown") or "Unknown",
                "full_answer": result.get("full_answer", "FINAL ANSWER: Unknown")
                or "FINAL ANSWER: Unknown",
            }
        )

    if missing_question_ids:
        print(
            "Missing answers for "
            f"{len(missing_question_ids)} questions. Filled with Unknown: {missing_question_ids}"
        )

    return submission_rows


def extract_final_answer(answer_text: str) -> str:
    answer = (answer_text or "").strip()
    patterns = [
        r"FINAL ANSWER:\s*(.+?)(?=\n|$)",
        r"final answer:\s*(.+?)(?=\n|$)",
        r"Final Answer:\s*(.+?)(?=\n|$)",
        r"ANSWER:\s*(.+?)(?=\n|$)",
        r"answer:\s*(.+?)(?=\n|$)",
        r"Answer:\s*(.+?)(?=\n|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, answer, re.IGNORECASE)
        if match:
            return match.group(1).strip()

    fallback_patterns = [
        r"(?:therefore|thus|so)[,:]?\s+the answer (?:is|should be)\s+(.+?)(?=[\.\n]|$)",
        r"the answer (?:is|should be)\s+(.+?)(?=[\.\n]|$)",
        r"so the answer should be[:\s]+(.+?)(?=[\.\n]|$)",
        r"the final result is[:\s]+(.+?)(?=[\.\n]|$)",
    ]
    for pattern in fallback_patterns:
        matches = re.findall(pattern, answer, re.IGNORECASE)
        if matches:
            return matches[-1].strip(" .")

    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    if lines:
        answer = lines[-1]
    else:
        answer = answer

    answer = answer.strip()
    if len(answer) >= 2 and answer[0] == answer[-1] and answer[0] in {"'", '"'}:
        answer = answer[1:-1].strip()

    bracket_match = re.fullmatch(r"\[(.+)\]", answer)
    if bracket_match:
        answer = bracket_match.group(1).strip()

    return answer


def clip_text(text: str, max_chars: Optional[int]) -> str:
    if max_chars is None or max_chars <= 0:
        return text
    if len(text) <= max_chars:
        return text
    marker = "\n...(truncated)...\n"
    keep = max_chars - len(marker)
    if keep <= 0:
        return text[:max_chars]
    head = keep // 2
    tail = keep - head
    return text[:head] + marker + text[-tail:]


def sanitize_doc_id(doc_id: str) -> str:
    safe = re.sub(r"[\\/:*?\"<>|]+", "_", str(doc_id))
    safe = safe.strip().strip(".")
    return safe or "unknown_doc"


def prepare_ocr_markdown_for_answer(markdown_text: str) -> str:
    text = markdown_text or ""
    text = re.sub(r"<img[^>]*>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"</?div[^>]*>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"assets/[^\s)\"']+", "", text)
    text = html.unescape(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def resize_image(image: Image.Image, scale: float) -> Image.Image:
    width, height = image.size
    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))
    if (new_width, new_height) == image.size:
        return image
    return image.resize((new_width, new_height), Image.Resampling.LANCZOS)


def load_answer_image(image_file) -> Image.Image:
    if isinstance(image_file, bytes):
        with Image.open(BytesIO(image_file)) as loaded_image:
            image = loaded_image.copy()
    elif isinstance(image_file, Image.Image):
        image = image_file.copy()
    elif isinstance(image_file, str):
        with Image.open(image_file) as loaded_image:
            image = loaded_image.copy()
    else:
        raise ValueError(f"Unsupported image type: {type(image_file)}")

    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


def encode_answer_image_to_jpeg_bytes(
    image: Image.Image,
    jpeg_quality: int,
) -> bytes:
    buffer = BytesIO()
    image.save(
        buffer,
        format="JPEG",
        quality=jpeg_quality,
        optimize=True,
        progressive=True,
    )
    return buffer.getvalue()


def build_answer_image_data_url(jpeg_bytes: bytes) -> str:
    encoded = base64.b64encode(jpeg_bytes).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def encode_answer_image_to_data_url(
    image_file,
    jpeg_quality: int = DEFAULT_ANSWER_JPEG_QUALITY,
    max_pixels: Optional[int] = None,
    max_data_uri_bytes: int = MAX_DATA_URI_ITEM_BYTES,
    min_jpeg_quality: int = MIN_ANSWER_JPEG_QUALITY,
) -> str:
    image = load_answer_image(image_file)

    if max_pixels is not None and max_pixels > 0:
        total_pixels = image.size[0] * image.size[1]
        if total_pixels > max_pixels:
            scale = (max_pixels / total_pixels) ** 0.5
            image = resize_image(image, scale)

    quality = max(1, min(int(jpeg_quality), 95))
    min_quality = max(1, min(int(min_jpeg_quality), quality))
    working_image = image
    last_size = None

    for _ in range(MAX_ANSWER_IMAGE_ENCODE_ATTEMPTS):
        jpeg_bytes = encode_answer_image_to_jpeg_bytes(
            working_image,
            jpeg_quality=quality,
        )
        data_url = build_answer_image_data_url(jpeg_bytes)
        data_url_size = len(data_url)
        if max_data_uri_bytes <= 0 or data_url_size <= max_data_uri_bytes:
            return data_url

        last_size = data_url_size
        if quality > min_quality:
            quality = max(min_quality, quality - 10)
            continue

        scale = ((max_data_uri_bytes / max(last_size, 1)) ** 0.5) * 0.95
        scale = min(0.85, max(0.3, scale))
        resized = resize_image(working_image, scale)
        if resized.size == working_image.size:
            break
        working_image = resized

    raise ValueError(
        "Failed to compress image below data-uri limit: "
        f"size={last_size}, limit={max_data_uri_bytes}, final_image_size={working_image.size}"
    )


def load_answer_topk_by_category(config_value: Optional[str]) -> Dict[str, int]:
    if not config_value:
        return {}

    config_path = Path(config_value)
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
    else:
        config = json.loads(config_value)

    if not isinstance(config, dict):
        raise ValueError("--answer_topk_by_category must be a JSON object or a path to one.")

    normalized = {}
    for key, value in config.items():
        normalized[str(key)] = int(value)
    return normalized


def resolve_answer_topk(
    sample: Dict,
    args,
    retrieval_item: Optional[Dict] = None,
) -> int:
    mapping = getattr(args, "answer_topk_by_category_map", {}) or {}
    doc_category = str(sample.get("doc_category") or "")
    if doc_category in mapping:
        return max(1, int(mapping[doc_category]))
    if "_default" in mapping:
        return max(1, int(mapping["_default"]))
    if args.answer_topk is not None:
        return max(1, int(args.answer_topk))

    candidate_pages = set()
    if retrieval_item is not None:
        for item in retrieval_item.get("bm25_topk", []):
            candidate_pages.add(int(item["page_index"]))
        for item in retrieval_item.get("image_topk", []):
            candidate_pages.add(int(item["page_index"]))
    total_length = len(candidate_pages)
    return max(1, max(10, total_length))


def merge_retrieval_pages(
    retrieval_item: Dict,
    answer_topk: int,
    bm25_weight: float,
    image_weight: float,
    rrf_k: int,
) -> List[Dict]:
    page_scores: Dict[int, Dict] = {}

    def add_items(items: List[Dict], weight: float, source: str) -> None:
        for rank, item in enumerate(items, start=1):
            page_index = int(item["page_index"])
            merged = page_scores.setdefault(
                page_index,
                {
                    "page_index": page_index,
                    "fusion_score": 0.0,
                    "sources": {},
                },
            )
            merged["fusion_score"] += weight * (1.0 / (rrf_k + rank))
            merged["sources"][source] = {
                "rank": rank,
                "score": float(item.get("score", 0.0)),
            }

    add_items(retrieval_item.get("bm25_topk", []), bm25_weight, "bm25")
    add_items(retrieval_item.get("image_topk", []), image_weight, "image")

    merged_pages = sorted(
        page_scores.values(),
        key=lambda item: (-item["fusion_score"], item["page_index"]),
    )
    return merged_pages[:answer_topk]


def load_ocr_text(ocr_dir: str, doc_id: str, page_index: int, max_chars: Optional[int]) -> str:
    ocr_path = Path(ocr_dir) / f"{sanitize_doc_id(doc_id)}_{page_index}.md"
    if not ocr_path.exists():
        return ""
    text = prepare_ocr_markdown_for_answer(ocr_path.read_text(encoding="utf-8"))
    return clip_text(text, max_chars)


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


def build_full_document_pages(sample: Dict) -> List[Dict]:
    total_pages = len(sample.get("document") or [])
    return [
        {
            "page_index": page_index,
            "fusion_score": None,
            "sources": {},
        }
        for page_index in range(1, total_pages + 1)
    ]


class RetrievalAnswerProcessor(Processor):
    def __init__(self, args, retrieval_results: Dict[str, Dict], **kwargs):
        super().__init__(args, **kwargs)
        self.api_key = args.api_key
        self.base_url = args.base_url
        self.model = args.model
        self.enable_thinking = not args.disable_thinking
        self.retrieval_results = retrieval_results
        self._client = None

    def get_client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def build_messages(
        self,
        sample: Dict,
        retrieval_item: Optional[Dict],
        image_quality: int = DEFAULT_ANSWER_JPEG_QUALITY,
        image_max_pixels: Optional[int] = None,
    ) -> List[Dict]:
        context_strategy = resolve_context_strategy(sample)
        include_ocr = should_include_ocr_in_answer(sample)
        if context_strategy == "full_document":
            context_pages = build_full_document_pages(sample)
            if include_ocr:
                instruction_text = (
                    "You are given a question and the full document.\n"
                    "This document type has relatively few pages but dense visual and spatial information.\n"
                    "Review all provided page images and OCR markdown together before answering.\n"
                    "Cross-check OCR against the original page images, and combine evidence across pages when helpful.\n"
                    "Only answer Unknown when the key evidence is genuinely absent or unreadable.\n\n"
                )
            else:
                instruction_text = (
                    "You are given a question and the full document.\n"
                    "This document type has relatively few pages but dense visual and spatial information.\n"
                    "Review all provided page images carefully before answering.\n"
                    "Use the page images as primary evidence, combine evidence across pages when helpful,\n"
                    "and only answer Unknown when the key evidence is genuinely absent or unreadable.\n\n"
                )
            ocr_max_chars = None
        else:
            if retrieval_item is None:
                raise KeyError(f"Missing retrieval result for sample id={sample['id']}")
            answer_topk = resolve_answer_topk(sample, self.args, retrieval_item=retrieval_item)
            context_pages = merge_retrieval_pages(
                retrieval_item=retrieval_item,
                answer_topk=answer_topk,
                bm25_weight=self.args.bm25_weight,
                image_weight=self.args.image_weight,
                rrf_k=self.args.rrf_k,
            )
            if include_ocr:
                instruction_text = (
                    "You are given a question and document pages selected by hybrid retrieval.\n"
                    "The pages were selected by combining BM25 over OCR text and image embedding similarity.\n"
                    "Each selected page includes the original page image and OCR markdown.\n"
                    "Use the provided pages as primary evidence, cross-check OCR against the image,\n"
                    "combine evidence across pages when helpful, and provide the best-supported answer you can infer.\n"
                    "Only answer Unknown when the key evidence is genuinely absent or unreadable.\n\n"
                )
            else:
                instruction_text = (
                    "You are given a question and document pages selected by hybrid retrieval.\n"
                    "The pages were selected by combining BM25 over OCR text and image embedding similarity.\n"
                    "Each selected page includes the original page image.\n"
                    "Use the provided page images as primary evidence, combine evidence across pages when helpful,\n"
                    "and provide the best-supported answer you can infer.\n"
                    "Only answer Unknown when the key evidence is genuinely absent or unreadable.\n\n"
                )
            ocr_max_chars = self.args.ocr_chars_per_page

        total_pages = len(sample["document"])

        content = [
            {
                "type": "text",
                "text": (
                    instruction_text
                    +
                    f"Context Strategy: {context_strategy}\n"
                    f"Document Category: {sample.get('doc_category', 'unknown')}\n"
                    f"Number of pages provided: {len(context_pages)}\n"
                    f"Total pages in document: {total_pages}\n"
                    f"Question: {sample['question']}"
                ),
            }
        ]

        selected_pages = []
        for page in context_pages:
            page_index = page["page_index"]
            if page_index < 1 or page_index > len(sample["document"]):
                continue

            image_bytes = sample["document"][page_index - 1]
            selected_pages.append(
                {
                    "page_index": page_index,
                    "fusion_score": page["fusion_score"],
                    "sources": page["sources"],
                }
            )

            page_header = f"Document Page {page_index} of {total_pages}"
            if context_strategy == "retrieval_fusion":
                evidence_parts = []
                bm25_source = page["sources"].get("bm25") or {}
                image_source = page["sources"].get("image") or {}
                if bm25_source.get("rank") is not None:
                    evidence_parts.append(f"bm25_rank={bm25_source['rank']}")
                if image_source.get("rank") is not None:
                    evidence_parts.append(f"image_rank={image_source['rank']}")
                if evidence_parts:
                    page_header += " [" + ", ".join(evidence_parts) + "]"

            content.append(
                {
                    "type": "text",
                    "text": page_header,
                }
            )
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

        content.append(
            {
                "type": "text",
                "text": "Answer the question strictly following the system instruction.",
            }
        )

        sample["selected_pages"] = selected_pages
        return [
            {
                "role": "system",
                "content": get_evaluation_prompt(),
            },
            {
                "role": "user",
                "content": content,
            },
        ]

    def call_qwen_api(self, messages: List[Dict]) -> Dict:
        extra_body = {"enable_thinking": self.enable_thinking}
        if self.enable_thinking and self.args.thinking_budget is not None:
            extra_body["thinking_budget"] = self.args.thinking_budget

        response = self.get_client().chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.args.temperature,
            max_tokens=self.args.max_tokens,
            max_completion_tokens=self.args.max_completion_tokens,
            extra_body=extra_body,
        )

        choice = response.choices[0]
        message = choice.message
        reasoning_content = getattr(message, "reasoning_content", "") or ""
        answer_content = message.content or ""
        finish_reason = choice.finish_reason
        answer_output = answer_content.strip()
        thinking_output = reasoning_content.strip()

        # Some responses arrive with reasoning populated but empty assistant content.
        if not answer_output and thinking_output:
            answer_output = thinking_output

        return {
            "thinking": thinking_output,
            "answer": answer_output,
            "finish_reason": finish_reason,
        }

    @staticmethod
    def is_payload_too_large_bad_request(exc: BadRequestError) -> bool:
        message = str(exc)
        return (
            (
                "String value length" in message
                and "exceeds the maximum allowed" in message
            )
            or "Exceeded limit on max bytes per data-uri item" in message
            or "max bytes per data-uri item" in message
        )

    def process_task(self, task: Dict):
        if task.get("response") and task.get("status") == "success":
            return self.return_output(True, task)

        retrieval_item = self.retrieval_results.get(task["id"])
        image_quality = DEFAULT_ANSWER_JPEG_QUALITY
        image_max_pixels = None
        while True:
            messages = self.build_messages(
                task,
                retrieval_item,
                image_quality=image_quality,
                image_max_pixels=image_max_pixels,
            )
            try:
                response = self.call_qwen_api(messages)
                break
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

        if response["finish_reason"] != "stop":
            print(
                f"Incomplete response\nfinish_reason: {response['finish_reason']}, retrying..."
            )
            return self.return_output(False, task)

        combined_answer = response["answer"] or response.get("thinking", "")
        task["full_answer"] = combined_answer
        task["thinking"] = response.get("thinking", "")
        task["status"] = "success"
        task["answer"] = extract_final_answer(combined_answer)
        task["context_strategy"] = resolve_context_strategy(task)
        task["image_quality"] = image_quality
        task["image_max_pixels"] = image_max_pixels
        task["retrieval"] = retrieval_item
        task.pop("document", None)

        return self.return_output(True, task)


if __name__ == "__main__":
    parser = Processor.get_parser()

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
        default="outputs/docvqa_retrieval_api/results.jsonl",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=str(os.getenv("DASHSCOPE_API_KEY")),
        help="DashScope API Key，默认读取环境变量 DASHSCOPE_API_KEY",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        help="DashScope OpenAI-compatible base URL",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="qwen3.5-27b",
        help="DashScope model name",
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
    parser.add_argument("--thinking_budget", type=int, default=16384)
    parser.add_argument("--disable_thinking", action="store_true", default=False)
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
        raise ValueError("Missing DashScope API key. Please set DASHSCOPE_API_KEY or pass --api_key.")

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

    processor = RetrievalAnswerProcessor(args, retrieval_results=retrieval_results)

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    results = processor(samples)

    results_answer = build_submission_rows(samples, results)

    json_path = args.output.replace(".jsonl", ".json")
    with open(json_path, "w", encoding="utf-8") as fout:
        json.dump(results_answer, fout, ensure_ascii=False, indent=4)
