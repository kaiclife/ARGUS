"""
针对 DocVQA parquet 的文档内检索：

1. OCR markdown 与问题做 BM25 匹配，返回 topk 页面。
2. 文档页图像与问题文本做跨模态 embedding 检索，返回 topk 页面。

输出为 JSONL，每个问题一行，包含 bm25_topk 与 image_topk。

使用示例：
    PYTHONPATH=. python -u src/longdoc/retriever.py \
        --input_path data/test.parquet \
        --ocr_dir ocr_results_glm \
        --output_path outputs/retrieval_topk/results_glm.jsonl \
        --api_key $DASHSCOPE_API_KEY
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
import os
import re
import time
import warnings
from collections import Counter
from io import BytesIO
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import requests
from PIL import Image
from requests.exceptions import RequestException


DEFAULT_EMBEDDING_API_URL = (
    "https://dashscope.aliyuncs.com/api/v1/services/embeddings/"
    "multimodal-embedding/multimodal-embedding"
)
DEFAULT_EMBEDDING_MODEL = "qwen3-vl-embedding"
MAX_EMBED_LONG_EDGE = 12_000
MAX_EMBED_TOTAL_PIXELS = 12_000_000

Image.MAX_IMAGE_PIXELS = None
warnings.simplefilter("ignore", Image.DecompressionBombWarning)


def resolve_default_input_path() -> Path:
    candidates = [
        Path("data.parquet"),
        Path("data/test.parquet"),
        Path("data/val.parquet"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "No default parquet file found. Please pass --input_path explicitly."
    )


def sanitize_doc_id(doc_id: str) -> str:
    safe = re.sub(r"[\\/:*?\"<>|]+", "_", str(doc_id))
    safe = safe.strip().strip(".")
    return safe or "unknown_doc"


def load_image_bytes(document_item: object) -> bytes:
    if isinstance(document_item, dict):
        image_bytes = document_item.get("bytes")
        image_path = document_item.get("path")
    else:
        image_bytes = None
        image_path = None

    if image_bytes:
        return image_bytes

    if image_path:
        return Path(image_path).read_bytes()

    raise ValueError("Document item does not contain usable image bytes or path.")


def image_bytes_to_data_uri(image_bytes: bytes) -> str:
    with Image.open(BytesIO(image_bytes)) as image:
        if image.mode != "RGB":
            image = image.convert("RGB")
        jpeg_bytes = compress_image_for_embedding(image)
    encoded = base64.b64encode(jpeg_bytes).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def resize_image(image: Image.Image, scale: float) -> Image.Image:
    width, height = image.size
    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))
    if (new_width, new_height) == image.size:
        return image
    return image.resize((new_width, new_height), Image.Resampling.LANCZOS)


def compress_image_for_embedding(image: Image.Image) -> bytes:
    width, height = image.size
    long_edge = max(width, height)
    total_pixels = width * height

    scale = 1.0
    if long_edge > MAX_EMBED_LONG_EDGE:
        scale = min(scale, MAX_EMBED_LONG_EDGE / long_edge)
    if total_pixels > MAX_EMBED_TOTAL_PIXELS:
        scale = min(scale, math.sqrt(MAX_EMBED_TOTAL_PIXELS / total_pixels))
    if scale < 1.0:
        image = resize_image(image, scale)

    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=85, optimize=True)
    return buffer.getvalue()


def strip_markdown_to_text(markdown_text: str) -> str:
    text = markdown_text or ""
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", text)
    text = re.sub(r"<img[^>]*>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"</?div[^>]*>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"`{1,3}", " ", text)
    text = re.sub(r"[*_>#\-]{1,}", " ", text)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text: str) -> List[str]:
    lowered = (text or "").lower()
    latin_tokens = re.findall(r"[a-z0-9]+", lowered)
    cjk_tokens = re.findall(r"[\u4e00-\u9fff]", lowered)
    return latin_tokens + cjk_tokens


class BM25Index:
    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents = list(documents)
        self.doc_tokens = [tokenize(doc) for doc in self.documents]
        self.doc_lens = [len(tokens) for tokens in self.doc_tokens]
        self.avgdl = sum(self.doc_lens) / max(len(self.doc_lens), 1)
        self.doc_freq: Dict[str, int] = {}
        self.term_freqs: List[Counter] = []

        for tokens in self.doc_tokens:
            tf = Counter(tokens)
            self.term_freqs.append(tf)
            for token in tf:
                self.doc_freq[token] = self.doc_freq.get(token, 0) + 1

        self.num_docs = len(self.documents)
        self.idf = {
            token: math.log(1 + (self.num_docs - df + 0.5) / (df + 0.5))
            for token, df in self.doc_freq.items()
        }

    def get_scores(self, query: str) -> np.ndarray:
        query_tokens = tokenize(query)
        scores = np.zeros(self.num_docs, dtype=np.float32)
        if not query_tokens or self.num_docs == 0:
            return scores

        for idx, tf in enumerate(self.term_freqs):
            doc_len = self.doc_lens[idx]
            norm = 1 - self.b + self.b * doc_len / max(self.avgdl, 1e-6)
            total = 0.0
            for token in query_tokens:
                freq = tf.get(token, 0)
                if freq == 0:
                    continue
                idf = self.idf.get(token, 0.0)
                denom = freq + self.k1 * norm
                total += idf * (freq * (self.k1 + 1)) / max(denom, 1e-6)
            scores[idx] = total
        return scores


class DashScopeMultiModalEmbeddingClient:
    def __init__(
        self,
        api_key: str,
        api_url: str = DEFAULT_EMBEDDING_API_URL,
        model: str = DEFAULT_EMBEDDING_MODEL,
        timeout: int = 180,
        dimension: Optional[int] = None,
        max_retries: int = 5,
    ):
        self.api_key = api_key
        self.api_url = api_url
        self.model = model
        self.timeout = timeout
        self.dimension = dimension
        self.output_dimension: Optional[int] = dimension
        self.max_retries = max_retries

    def _request_embeddings(self, contents: Sequence[Dict[str, str]]) -> List[np.ndarray]:
        payload: Dict[str, object] = {
            "model": self.model,
            "input": {"contents": list(contents)},
        }
        if self.dimension is not None:
            payload["parameters"] = {"dimension": self.dimension}

        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = requests.post(
                    self.api_url,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self.timeout,
                )
                if not response.ok:
                    raise RuntimeError(
                        f"Embedding request failed: status={response.status_code}, "
                        f"body={response.text[:1000]}"
                    )
                data = response.json()
                break
            except (RequestException, ValueError, RuntimeError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    raise
                time.sleep(min(2 ** (attempt - 1), 8))
        else:
            raise RuntimeError(f"Embedding request failed after retries: {last_error}")

        embeddings = data.get("output", {}).get("embeddings", [])
        if not embeddings:
            raise RuntimeError(f"Empty embeddings response: {data}")

        ordered = sorted(embeddings, key=lambda item: item.get("index", 0))
        vectors = [np.asarray(item["embedding"], dtype=np.float32) for item in ordered]
        if vectors and self.output_dimension is None:
            self.output_dimension = int(vectors[0].shape[0])
        return vectors

    def embed_texts(self, texts: Sequence[str], batch_size: int = 20) -> List[np.ndarray]:
        vectors: List[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            contents = [{"text": text} for text in batch]
            vectors.extend(self._request_embeddings(contents))
        return vectors

    def embed_images(self, image_bytes_list: Sequence[bytes], batch_size: int = 5) -> List[np.ndarray]:
        vectors: List[np.ndarray] = []
        for start in range(0, len(image_bytes_list), batch_size):
            batch = image_bytes_list[start : start + batch_size]
            contents = [{"image": image_bytes_to_data_uri(image_bytes)} for image_bytes in batch]
            try:
                vectors.extend(self._request_embeddings(contents))
            except Exception:
                if len(batch) == 1:
                    if self.output_dimension is None:
                        raise
                    vectors.append(np.zeros((self.output_dimension,), dtype=np.float32))
                    continue
                for image_bytes in batch:
                    single_contents = [{"image": image_bytes_to_data_uri(image_bytes)}]
                    try:
                        vectors.extend(self._request_embeddings(single_contents))
                    except Exception:
                        if self.output_dimension is None:
                            raise
                        vectors.append(np.zeros((self.output_dimension,), dtype=np.float32))
        return vectors


def cosine_scores(matrix: np.ndarray, query_vector: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return np.zeros((0,), dtype=np.float32)

    matrix_norm = np.linalg.norm(matrix, axis=1)
    query_norm = np.linalg.norm(query_vector)
    denom = np.maximum(matrix_norm * max(query_norm, 1e-12), 1e-12)
    return (matrix @ query_vector) / denom


def topk_indices(scores: np.ndarray, topk: int, min_score: Optional[float] = None) -> List[int]:
    if scores.size == 0 or topk <= 0:
        return []

    candidate_indices = np.argsort(-scores)
    results = []
    for idx in candidate_indices:
        score = float(scores[idx])
        if min_score is not None and score < min_score:
            continue
        results.append(int(idx))
        if len(results) >= topk:
            break
    return results


def iter_doc_rows(parquet_path: Path, batch_size: int) -> Iterator[Dict]:
    parquet_file = pq.ParquetFile(parquet_path)
    for batch in parquet_file.iter_batches(
        columns=["doc_id", "doc_category", "document", "questions"],
        batch_size=batch_size,
    ):
        for row in batch.to_pylist():
            yield row


def load_ocr_texts(doc_id: str, num_pages: int, ocr_dir: Path) -> List[str]:
    safe_doc_id = sanitize_doc_id(doc_id)
    texts = []
    for page_index in range(1, num_pages + 1):
        ocr_path = ocr_dir / f"{safe_doc_id}_{page_index}.md"
        if ocr_path.exists():
            markdown_text = ocr_path.read_text(encoding="utf-8")
            texts.append(strip_markdown_to_text(markdown_text))
        else:
            texts.append("")
    return texts


def embedding_cache_path(cache_dir: Path, doc_id: str, page_index: int) -> Path:
    return cache_dir / f"{sanitize_doc_id(doc_id)}_{page_index}.npy"


def ensure_page_embeddings(
    doc_id: str,
    document_items: Sequence[object],
    cache_dir: Path,
    client: DashScopeMultiModalEmbeddingClient,
    image_batch_size: int,
) -> np.ndarray:
    cache_dir.mkdir(parents=True, exist_ok=True)
    page_vectors: List[Optional[np.ndarray]] = [None] * len(document_items)
    missing_indices: List[int] = []
    missing_images: List[bytes] = []

    for page_offset, document_item in enumerate(document_items):
        page_index = page_offset + 1
        cache_path = embedding_cache_path(cache_dir, doc_id, page_index)
        if cache_path.exists():
            page_vectors[page_offset] = np.load(cache_path)
            continue

        missing_indices.append(page_offset)
        missing_images.append(load_image_bytes(document_item))

    if missing_images:
        vectors = client.embed_images(missing_images, batch_size=image_batch_size)
        for page_offset, vector in zip(missing_indices, vectors):
            page_index = page_offset + 1
            cache_path = embedding_cache_path(cache_dir, doc_id, page_index)
            np.save(cache_path, vector)
            page_vectors[page_offset] = vector

    return np.vstack(page_vectors).astype(np.float32) if page_vectors else np.zeros((0, 0), dtype=np.float32)


def build_bm25_results(
    scores: np.ndarray,
    doc_id: str,
    ocr_dir: Path,
    topk: int,
) -> List[Dict]:
    results = []
    for idx in topk_indices(scores, topk=topk, min_score=1e-8):
        page_index = idx + 1
        results.append(
            {
                "page_index": page_index,
                "score": float(scores[idx]),
                "ocr_path": str((ocr_dir / f"{sanitize_doc_id(doc_id)}_{page_index}.md").resolve()),
            }
        )
    return results


def build_image_results(scores: np.ndarray, topk: int) -> List[Dict]:
    results = []
    for idx in topk_indices(scores, topk=topk, min_score=None):
        results.append(
            {
                "page_index": idx + 1,
                "score": float(scores[idx]),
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
) -> List[Dict]:
    doc_id = row["doc_id"]
    document_items = row.get("document") or []
    questions = row.get("questions") or {}
    question_ids = questions.get("question_id") or []
    question_texts = questions.get("question") or []

    ocr_texts = load_ocr_texts(doc_id, len(document_items), ocr_dir)
    bm25_index = BM25Index(ocr_texts)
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
        bm25_scores = bm25_index.get_scores(question)
        image_scores = cosine_scores(page_embeddings, query_vector)
        outputs.append(
            {
                "id": f"{doc_id}_{question_id}",
                "doc_id": doc_id,
                "doc_category": row.get("doc_category"),
                "question_id": question_id,
                "question": question,
                "bm25_topk": build_bm25_results(
                    scores=bm25_scores,
                    doc_id=doc_id,
                    ocr_dir=ocr_dir,
                    topk=topk,
                ),
                "image_topk": build_image_results(
                    scores=image_scores,
                    topk=topk,
                ),
            }
        )
    return outputs


def write_jsonl(path: Path, rows: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fout:
        for row in rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, rows: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fout:
        for row in rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
        fout.flush()


def load_existing_ids(path: Path) -> set:
    if not path.exists():
        return set()
    existing_ids = set()
    with path.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if item.get("id"):
                existing_ids.add(item["id"])
    return existing_ids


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
        default="outputs/retrieval_topk/results.jsonl",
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
        default=5,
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
