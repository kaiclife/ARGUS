"""
针对 DocVQA parquet 的文档内检索（chunk BM25 版本）：

1. OCR markdown 在页内切成多个 chunk，与问题做 BM25 匹配。
2. 同一页取最高 chunk 分数作为该页的 BM25 分数。
3. 文档页图像与问题文本做跨模态 embedding 检索，返回 topk 页面。

输出为 JSONL，每个问题一行，包含 bm25_topk 与 image_topk。

使用示例：
    PYTHONPATH=. python -u src/longdoc/retriever_new.py \
        --input_path data/test.parquet \
        --ocr_dir ocr_results \
        --output_path outputs/retrieval_topk/results_chunk_bm25.jsonl \
        --api_key $DASHSCOPE_API_KEY
"""

from __future__ import annotations

import argparse
import html
import os
import re
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from src.longdoc.retriever import (
    DEFAULT_EMBEDDING_API_URL,
    DEFAULT_EMBEDDING_MODEL,
    BM25Index,
    DashScopeMultiModalEmbeddingClient,
    append_jsonl,
    build_image_results,
    ensure_page_embeddings,
    iter_doc_rows,
    load_existing_ids,
    resolve_default_input_path,
    sanitize_doc_id,
    strip_markdown_to_text,
    tokenize,
    topk_indices,
)


DEFAULT_TOPK = 25
DEFAULT_BM25_CHUNK_MAX_TOKENS = 180
DEFAULT_BM25_MIN_CHUNK_TOKENS = 24
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[。！？.!?;；:：])\s+")


def normalize_markdown_for_chunking(markdown_text: str) -> str:
    text = markdown_text or ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", "\n", text)
    text = re.sub(r"<img[^>]*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</?div[^>]*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"assets/[^\s)\"']+", " ", text)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"(?m)^[ \t]*#{1,6}[ \t]*", "", text)
    text = re.sub(r"(?m)^[ \t]*[-*+][ \t]+", "", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("`", " ")
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_page_blocks(markdown_text: str) -> List[str]:
    cleaned = normalize_markdown_for_chunking(markdown_text)
    if not cleaned:
        return []

    blocks = []
    for raw_block in re.split(r"\n\s*\n+", cleaned):
        lines = [line.strip() for line in raw_block.splitlines() if line.strip()]
        if not lines:
            continue
        block = re.sub(r"\s+", " ", " ".join(lines)).strip()
        if block:
            blocks.append(block)
    return blocks


def split_text_by_words(text: str, max_tokens: int) -> List[str]:
    words = text.split()
    if not words:
        return []

    if len(words) <= max_tokens:
        return [" ".join(words)]

    chunks = []
    for start in range(0, len(words), max_tokens):
        chunk = " ".join(words[start : start + max_tokens]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def split_oversized_block(block: str, max_tokens: int) -> List[str]:
    segments = [segment.strip() for segment in SENTENCE_BOUNDARY_RE.split(block) if segment.strip()]
    if len(segments) <= 1:
        return split_text_by_words(block, max_tokens=max_tokens)

    chunks = []
    current_parts: List[str] = []
    current_tokens = 0
    for segment in segments:
        segment_tokens = len(tokenize(segment))
        if segment_tokens == 0:
            continue

        if segment_tokens > max_tokens:
            if current_parts:
                chunks.append(" ".join(current_parts).strip())
                current_parts = []
                current_tokens = 0
            chunks.extend(split_text_by_words(segment, max_tokens=max_tokens))
            continue

        if current_parts and current_tokens + segment_tokens > max_tokens:
            chunks.append(" ".join(current_parts).strip())
            current_parts = [segment]
            current_tokens = segment_tokens
        else:
            current_parts.append(segment)
            current_tokens += segment_tokens

    if current_parts:
        chunks.append(" ".join(current_parts).strip())

    return [chunk for chunk in chunks if chunk]


def finalize_chunks(
    chunks: Sequence[str],
    max_tokens: int,
    min_tokens: int,
) -> List[str]:
    finalized: List[str] = []
    for chunk in chunks:
        chunk = re.sub(r"\s+", " ", chunk).strip()
        if not chunk:
            continue

        if finalized and len(tokenize(chunk)) < min_tokens:
            merged = f"{finalized[-1]} {chunk}".strip()
            if len(tokenize(merged)) <= max_tokens + min_tokens:
                finalized[-1] = merged
                continue

        finalized.append(chunk)

    return finalized


def build_page_chunks(
    markdown_text: str,
    max_tokens: int,
    min_tokens: int,
) -> List[str]:
    blocks = extract_page_blocks(markdown_text)
    if not blocks:
        fallback = strip_markdown_to_text(markdown_text)
        if not fallback:
            return []
        return finalize_chunks(
            split_oversized_block(fallback, max_tokens=max_tokens),
            max_tokens=max_tokens,
            min_tokens=min_tokens,
        )

    chunks: List[str] = []
    current_parts: List[str] = []
    current_tokens = 0
    for block in blocks:
        block_tokens = len(tokenize(block))
        if block_tokens == 0:
            continue

        if block_tokens > max_tokens:
            if current_parts:
                chunks.append(" ".join(current_parts).strip())
                current_parts = []
                current_tokens = 0
            chunks.extend(split_oversized_block(block, max_tokens=max_tokens))
            continue

        if current_parts and current_tokens + block_tokens > max_tokens:
            chunks.append(" ".join(current_parts).strip())
            current_parts = [block]
            current_tokens = block_tokens
        else:
            current_parts.append(block)
            current_tokens += block_tokens

    if current_parts:
        chunks.append(" ".join(current_parts).strip())

    return finalize_chunks(
        chunks,
        max_tokens=max_tokens,
        min_tokens=min_tokens,
    )


def load_page_chunk_records(
    doc_id: str,
    num_pages: int,
    ocr_dir: Path,
    max_tokens: int,
    min_tokens: int,
) -> List[Dict]:
    safe_doc_id = sanitize_doc_id(doc_id)
    chunk_records: List[Dict] = []
    for page_index in range(1, num_pages + 1):
        ocr_path = ocr_dir / f"{safe_doc_id}_{page_index}.md"
        if not ocr_path.exists():
            continue

        markdown_text = ocr_path.read_text(encoding="utf-8")
        page_chunks = build_page_chunks(
            markdown_text,
            max_tokens=max_tokens,
            min_tokens=min_tokens,
        )
        for chunk_index, chunk_text in enumerate(page_chunks):
            chunk_records.append(
                {
                    "page_index": page_index,
                    "chunk_index": chunk_index,
                    "text": chunk_text,
                    "ocr_path": str(ocr_path.resolve()),
                }
            )
    return chunk_records


def build_bm25_results_from_chunk_scores(
    chunk_scores: np.ndarray,
    chunk_records: Sequence[Dict],
    doc_id: str,
    ocr_dir: Path,
    num_pages: int,
    topk: int,
) -> List[Dict]:
    page_scores = np.zeros((num_pages,), dtype=np.float32)
    for score, record in zip(chunk_scores, chunk_records):
        page_offset = int(record["page_index"]) - 1
        if 0 <= page_offset < num_pages and score > page_scores[page_offset]:
            page_scores[page_offset] = float(score)

    results = []
    for page_offset in topk_indices(page_scores, topk=topk, min_score=1e-8):
        page_index = page_offset + 1
        results.append(
            {
                "page_index": page_index,
                "score": float(page_scores[page_offset]),
                "ocr_path": str((ocr_dir / f"{sanitize_doc_id(doc_id)}_{page_index}.md").resolve()),
            }
        )
    return results


def process_document(
    row: Dict,
    ocr_dir: Path,
    topk: int,
    image_cache_dir: Path,
    client: DashScopeMultiModalEmbeddingClient,
    image_batch_size: int,
    bm25_chunk_max_tokens: int,
    bm25_min_chunk_tokens: int,
) -> List[Dict]:
    doc_id = row["doc_id"]
    document_items = row.get("document") or []
    questions = row.get("questions") or {}
    question_ids = questions.get("question_id") or []
    question_texts = questions.get("question") or []

    chunk_records = load_page_chunk_records(
        doc_id=doc_id,
        num_pages=len(document_items),
        ocr_dir=ocr_dir,
        max_tokens=bm25_chunk_max_tokens,
        min_tokens=bm25_min_chunk_tokens,
    )
    bm25_index = BM25Index([record["text"] for record in chunk_records])
    page_embeddings = ensure_page_embeddings(
        doc_id=doc_id,
        document_items=document_items,
        cache_dir=image_cache_dir,
        client=client,
        image_batch_size=image_batch_size,
    )

    query_vectors = client.embed_texts(question_texts) if question_texts else []
    outputs = []
    for question_id, question, query_vector in zip(question_ids, question_texts, query_vectors):
        chunk_scores = bm25_index.get_scores(question)
        image_scores = cosine_scores(page_embeddings, query_vector)
        outputs.append(
            {
                "id": f"{doc_id}_{question_id}",
                "doc_id": doc_id,
                "doc_category": row.get("doc_category"),
                "question_id": question_id,
                "question": question,
                "bm25_topk": build_bm25_results_from_chunk_scores(
                    chunk_scores=chunk_scores,
                    chunk_records=chunk_records,
                    doc_id=doc_id,
                    ocr_dir=ocr_dir,
                    num_pages=len(document_items),
                    topk=topk,
                ),
                "image_topk": build_image_results(
                    scores=image_scores,
                    topk=topk,
                ),
            }
        )
    return outputs


def cosine_scores(matrix: np.ndarray, query_vector: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return np.zeros((0,), dtype=np.float32)

    matrix_norm = np.linalg.norm(matrix, axis=1)
    query_norm = np.linalg.norm(query_vector)
    denom = np.maximum(matrix_norm * max(query_norm, 1e-12), 1e-12)
    return (matrix @ query_vector) / denom


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_path",
        type=str,
        default=str(resolve_default_input_path()),
        help="Path to parquet file containing doc_id/document/questions.",
    )
    parser.add_argument(
        "--ocr_dir",
        type=str,
        default="ocr_results",
        help="Directory containing OCR markdown files.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="outputs/retrieval_topk/results_chunk_bm25.jsonl",
        help="Where to write retrieval results.",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default='sk-28459017f3324e82b11ca4f504667b58',
        help="DashScope API key. Defaults to DASHSCOPE_API_KEY.",
    )
    parser.add_argument(
        "--embedding_api_url",
        type=str,
        default=DEFAULT_EMBEDDING_API_URL,
        help="DashScope multimodal embedding endpoint.",
    )
    parser.add_argument(
        "--embedding_model",
        type=str,
        default=DEFAULT_EMBEDDING_MODEL,
        help="Multimodal embedding model name.",
    )
    parser.add_argument(
        "--embedding_dimension",
        type=int,
        default=None,
        help="Optional embedding dimension override.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=DEFAULT_TOPK,
        help="Top-k pages to keep for both BM25 and image retrieval.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Parquet batch size when streaming rows.",
    )
    parser.add_argument(
        "--image_batch_size",
        type=int,
        default=5,
        help="How many page images to send per embedding request.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=180,
        help="HTTP timeout for embedding requests.",
    )
    parser.add_argument(
        "--doc_id",
        type=str,
        default=None,
        help="Only process a specific doc_id.",
    )
    parser.add_argument(
        "--question_id",
        type=str,
        default=None,
        help="Only keep one question_id in the output.",
    )
    parser.add_argument(
        "--image_cache_dir",
        type=str,
        default="outputs/retrieval_topk/image_embedding_cache",
        help="Directory used to cache page image embeddings.",
    )
    parser.add_argument(
        "--max_retries",
        type=int,
        default=5,
        help="Retry count for each embedding API request.",
    )
    parser.add_argument(
        "--bm25_chunk_max_tokens",
        type=int,
        default=DEFAULT_BM25_CHUNK_MAX_TOKENS,
        help="Maximum token budget for one OCR chunk inside a page.",
    )
    parser.add_argument(
        "--bm25_min_chunk_tokens",
        type=int,
        default=DEFAULT_BM25_MIN_CHUNK_TOKENS,
        help="Merge trailing tiny OCR chunks into neighbors when possible.",
    )
    parser.add_argument(
        "--force_rewrite",
        action="store_true",
        default=False,
        help="Overwrite output_path instead of resuming from existing results.",
    )
    return parser


def main(args: argparse.Namespace) -> None:
    if not args.api_key:
        raise ValueError("Missing DashScope API key. Please pass --api_key or set DASHSCOPE_API_KEY.")

    input_path = Path(args.input_path)
    ocr_dir = Path(args.ocr_dir)
    output_path = Path(args.output_path)
    image_cache_dir = Path(args.image_cache_dir)

    print(f"Reading parquet from: {input_path}")
    print(f"Reading OCR markdown from: {ocr_dir}")
    print(f"Writing retrieval results to: {output_path}")
    print(
        "Chunk BM25 config: "
        f"topk={args.topk}, "
        f"bm25_chunk_max_tokens={args.bm25_chunk_max_tokens}, "
        f"bm25_min_chunk_tokens={args.bm25_min_chunk_tokens}"
    )

    client = DashScopeMultiModalEmbeddingClient(
        api_key=args.api_key,
        api_url=args.embedding_api_url,
        model=args.embedding_model,
        timeout=args.timeout,
        dimension=args.embedding_dimension,
        max_retries=args.max_retries,
    )

    if args.force_rewrite and output_path.exists():
        output_path.unlink()

    existing_ids = load_existing_ids(output_path)
    total_written = len(existing_ids)
    for row in iter_doc_rows(input_path, batch_size=args.batch_size):
        doc_id = row["doc_id"]
        if args.doc_id and doc_id != args.doc_id:
            continue

        question_ids = ((row.get("questions") or {}).get("question_id") or [])
        doc_result_ids = {f"{doc_id}_{question_id}" for question_id in question_ids}
        if doc_result_ids and doc_result_ids.issubset(existing_ids):
            print(f"Skipped doc_id={doc_id}, all questions already exist in output")
            continue

        results = process_document(
            row=row,
            ocr_dir=ocr_dir,
            topk=args.topk,
            image_cache_dir=image_cache_dir,
            client=client,
            image_batch_size=args.image_batch_size,
            bm25_chunk_max_tokens=args.bm25_chunk_max_tokens,
            bm25_min_chunk_tokens=args.bm25_min_chunk_tokens,
        )
        if args.question_id:
            results = [item for item in results if item["question_id"] == args.question_id]
        results = [item for item in results if item["id"] not in existing_ids]

        if results:
            append_jsonl(output_path, results)
            for item in results:
                existing_ids.add(item["id"])
            total_written += len(results)
        print(f"Processed doc_id={doc_id}, questions={len(results)}")

    print(f"Done. Total questions written: {total_written}")


if __name__ == "__main__":
    main(build_parser().parse_args())
