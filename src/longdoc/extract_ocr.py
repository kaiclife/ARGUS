"""
批量提取 parquet 中 document 字段的 OCR markdown。

默认会读取 data.parquet / data/test.parquet / data/val.parquet 中存在的第一个文件，
并将 document 列里的每张图片发送到 OCR 服务，保存为：

    ocr_results/{doc_id}_{page_index}.md

使用示例：
    PYTHONPATH=. python -u src/longdoc/extract_ocr.py \
        --input_path data/test.parquet \
        --output_dir ocr_results
"""

from __future__ import annotations

import argparse
import base64
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import pyarrow.parquet as pq
import requests
from PIL import Image


DEFAULT_API_URL = "https://iav1s8c3kfheabz4.aistudio-app.com/layout-parsing"
DEFAULT_TOKEN = "Baidu ai studio token"
DEFAULT_IGNORE_LABELS = ["footer_image", "number", "footnote"]
DEFAULT_SINGLE_PAGE_TARGET_TILE_PIXELS = 2_400_000
DEFAULT_SINGLE_PAGE_MAX_TILES = 6
DEFAULT_SINGLE_PAGE_MIN_TILES = 2
DEFAULT_SINGLE_PAGE_OVERLAP_RATIO = 0.08
DEFAULT_SINGLE_PAGE_MIN_OVERLAP_PX = 48
DEFAULT_SINGLE_PAGE_MAX_OVERLAP_PX = 160
DEFAULT_BLOCK_DEDUP_MIN_CHARS = 12

Image.MAX_IMAGE_PIXELS = None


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


def iter_document_images(parquet_path: Path, batch_size: int) -> Iterator[Dict]:
    parquet_file = pq.ParquetFile(parquet_path)
    for batch in parquet_file.iter_batches(
        columns=["doc_id", "document"], batch_size=batch_size
    ):
        for row in batch.to_pylist():
            doc_id = row.get("doc_id")
            document = row.get("document") or []
            for page_index, item in enumerate(document, start=1):
                yield {
                    "doc_id": doc_id,
                    "page_index": page_index,
                    "document_item": item,
                }


def normalize_relative_asset_path(relative_path: str) -> Path:
    parts = [part for part in Path(relative_path).parts if part not in ("", ".", "..")]
    if not parts:
        raise ValueError(f"Invalid asset path: {relative_path}")
    return Path(*parts)


def rewrite_markdown_asset_paths(markdown_text: str, path_mapping: Dict[str, str]) -> str:
    updated_text = markdown_text
    for old_path in sorted(path_mapping.keys(), key=len, reverse=True):
        updated_text = updated_text.replace(old_path, path_mapping[old_path])
    return updated_text


def prefix_ocr_assets(
    markdown_text: str,
    markdown_images: Dict[str, str],
    asset_prefix: str,
) -> Dict[str, object]:
    path_mapping: Dict[str, str] = {}
    updated_images: Dict[str, str] = {}

    for relative_path, image_url in markdown_images.items():
        prefixed_path = (
            Path(asset_prefix) / normalize_relative_asset_path(relative_path)
        ).as_posix()
        path_mapping[relative_path] = prefixed_path
        updated_images[prefixed_path] = image_url

    return {
        "markdown_text": rewrite_markdown_asset_paths(markdown_text, path_mapping),
        "markdown_images": updated_images,
    }


def markdown_blocks(markdown_text: str) -> List[str]:
    text = (markdown_text or "").strip()
    if not text:
        return []
    return [block.strip() for block in re.split(r"\n\s*\n+", text) if block.strip()]


def dedup_key_for_block(block: str) -> Optional[str]:
    normalized = block or ""
    normalized = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", normalized)
    normalized = re.sub(r"<img[^>]*>", " ", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"</?div[^>]*>", " ", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\s+", " ", normalized).strip().lower()
    if len(normalized) < DEFAULT_BLOCK_DEDUP_MIN_CHARS:
        return None
    return normalized


def merge_markdown_texts(
    primary_texts: Sequence[str],
    supplement_texts: Sequence[str],
) -> str:
    merged_blocks: List[str] = []
    seen_keys = set()

    for text_group in (primary_texts, supplement_texts):
        for markdown_text in text_group:
            for block in markdown_blocks(markdown_text):
                dedup_key = dedup_key_for_block(block)
                if dedup_key and dedup_key in seen_keys:
                    continue
                merged_blocks.append(block)
                if dedup_key:
                    seen_keys.add(dedup_key)

    return "\n\n".join(merged_blocks).strip()


def encode_image_to_png_bytes(image: Image.Image) -> bytes:
    output = BytesIO()
    image.save(output, format="PNG", optimize=True)
    return output.getvalue()


def choose_vertical_tile_grid(
    width: int,
    height: int,
    target_tile_pixels: int,
    max_tiles: int,
    min_tiles: int,
) -> Tuple[int, int]:
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size: width={width}, height={height}")

    max_tiles = max(1, max_tiles)
    max_rows = min(max_tiles, height)
    min_tiles = min(max(1, min_tiles), max_tiles, max_rows)

    best_grid = (1, 1)
    best_score: Optional[Tuple[bool, int, int]] = None

    for rows in range(1, max_rows + 1):
        if rows < min_tiles:
            continue

        tile_height = math.ceil(height / rows)
        tile_area = width * tile_height
        over_target = max(0, tile_area - max(1, target_tile_pixels))
        score = (over_target > 0, over_target, rows)

        if best_score is None or score < best_score:
            best_score = score
            best_grid = (rows, 1)

    return best_grid


def build_tile_boxes(
    width: int,
    height: int,
    rows: int,
    cols: int,
    overlap_ratio: float,
) -> List[Tuple[int, int, Tuple[int, int, int, int]]]:
    base_tile_width = width / cols
    base_tile_height = height / rows
    overlap_x = 0
    overlap_y = 0

    if cols > 1:
        overlap_x = int(math.ceil(base_tile_width * max(0.0, overlap_ratio)))
        overlap_x = max(DEFAULT_SINGLE_PAGE_MIN_OVERLAP_PX, overlap_x)
        overlap_x = min(DEFAULT_SINGLE_PAGE_MAX_OVERLAP_PX, overlap_x)
        overlap_x = min(overlap_x, max(0, int(base_tile_width * 0.35)))

    if rows > 1:
        overlap_y = int(math.ceil(base_tile_height * max(0.0, overlap_ratio)))
        overlap_y = max(DEFAULT_SINGLE_PAGE_MIN_OVERLAP_PX, overlap_y)
        overlap_y = min(DEFAULT_SINGLE_PAGE_MAX_OVERLAP_PX, overlap_y)
        overlap_y = min(overlap_y, max(0, int(base_tile_height * 0.35)))

    boxes: List[Tuple[int, int, Tuple[int, int, int, int]]] = []
    for row_index in range(rows):
        for col_index in range(cols):
            base_left = int(round(col_index * width / cols))
            base_right = int(round((col_index + 1) * width / cols))
            base_top = int(round(row_index * height / rows))
            base_bottom = int(round((row_index + 1) * height / rows))

            left = 0 if col_index == 0 else max(0, base_left - overlap_x)
            right = width if col_index == cols - 1 else min(width, base_right + overlap_x)
            top = 0 if row_index == 0 else max(0, base_top - overlap_y)
            bottom = height if row_index == rows - 1 else min(height, base_bottom + overlap_y)

            if right <= left or bottom <= top:
                continue
            boxes.append((row_index, col_index, (left, top, right, bottom)))

    return boxes


def save_markdown_images(
    output_dir: Path,
    doc_id: str,
    page_index: int,
    markdown_images: Dict[str, str],
    timeout: int,
) -> Dict[str, str]:
    safe_doc_id = sanitize_doc_id(doc_id)
    path_mapping: Dict[str, str] = {}

    for relative_path, image_url in markdown_images.items():
        safe_relative_path = normalize_relative_asset_path(relative_path)
        new_relative_path = (
            Path("assets") / f"{safe_doc_id}_{page_index}" / safe_relative_path
        )
        output_path = output_dir / new_relative_path
        output_path.parent.mkdir(parents=True, exist_ok=True)

        image_response = requests.get(image_url, timeout=timeout)
        image_response.raise_for_status()
        output_path.write_bytes(image_response.content)

        path_mapping[relative_path] = new_relative_path.as_posix()

    return path_mapping


def request_ocr_result(
    image_bytes: bytes,
    api_url: str,
    token: str,
    timeout: int,
) -> Dict[str, object]:
    payload = {
        "file": base64.b64encode(image_bytes).decode("ascii"),
        "fileType": 1,
        "markdownIgnoreLabels": DEFAULT_IGNORE_LABELS,
        "useDocOrientationClassify": False,
        "useDocUnwarping": False,
        "useLayoutDetection": True,
        "useChartRecognition": False,
        "useSealRecognition": True,
        "useOcrForImageBlock": True,
        "mergeTables": True,
        "relevelTitles": True,
        "layoutShapeMode": "auto",
        "promptLabel": "ocr",
        "repetitionPenalty": 1,
        "temperature": 0,
        "topP": 1,
        "minPixels": 147384,
        "maxPixels": 3211264,
        "layoutNms": True,
        "restructurePages": True,
    }
    headers = {
        "Authorization": f"token {token}",
        "Content-Type": "application/json",
    }

    response = requests.post(api_url, json=payload, headers=headers, timeout=timeout)
    response.raise_for_status()
    data = response.json()

    result = data.get("result") or {}
    layout_results = result.get("layoutParsingResults") or []
    markdown_texts = []
    markdown_images: Dict[str, str] = {}
    for item in layout_results:
        markdown = item.get("markdown") or {}
        text = (markdown.get("text") or "").strip()
        if text:
            markdown_texts.append(text)
        for relative_path, image_url in (markdown.get("images") or {}).items():
            if relative_path and image_url:
                markdown_images[relative_path] = image_url

    return {
        "markdown_text": "\n\n".join(markdown_texts) if markdown_texts else "",
        "markdown_images": markdown_images,
    }


def request_single_page_chunked_ocr_result(
    image_bytes: bytes,
    api_url: str,
    token: str,
    timeout: int,
    target_tile_pixels: int,
    max_tiles: int,
    min_tiles: int,
    overlap_ratio: float,
) -> Dict[str, object]:
    with Image.open(BytesIO(image_bytes)) as image:
        image.load()
        rows, cols = choose_vertical_tile_grid(
            width=image.width,
            height=image.height,
            target_tile_pixels=target_tile_pixels,
            max_tiles=max_tiles,
            min_tiles=min_tiles,
        )
        tile_boxes = build_tile_boxes(
            width=image.width,
            height=image.height,
            rows=rows,
            cols=cols,
            overlap_ratio=overlap_ratio,
        )

        tile_results = []
        for row_index, col_index, crop_box in tile_boxes:
            tile_image = image.crop(crop_box).copy()
            tile_bytes = encode_image_to_png_bytes(tile_image)
            raw_tile_result = request_ocr_result(
                image_bytes=tile_bytes,
                api_url=api_url,
                token=token,
                timeout=timeout,
            )
            tile_results.append(
                prefix_ocr_assets(
                    markdown_text=raw_tile_result["markdown_text"],
                    markdown_images=raw_tile_result["markdown_images"],
                    asset_prefix=f"tiles/r{row_index + 1:02d}_c{col_index + 1:02d}",
                )
            )

    merged_text = merge_markdown_texts(
        primary_texts=[item["markdown_text"] for item in tile_results],
        supplement_texts=[],
    )
    merged_images: Dict[str, str] = {}
    for item in tile_results:
        merged_images.update(item["markdown_images"])

    return {
        "markdown_text": merged_text,
        "markdown_images": merged_images,
        "tile_count": len(tile_results),
        "tile_grid": {"rows": rows, "cols": cols},
    }


def save_markdown(
    output_dir: Path,
    doc_id: str,
    page_index: int,
    markdown_text: str,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{sanitize_doc_id(doc_id)}_{page_index}.md"
    output_path.write_text(markdown_text, encoding="utf-8")
    return output_path


def process_image(
    item: Dict,
    output_dir: Path,
    api_url: str,
    token: str,
    timeout: int,
    max_retries: int,
    skip_existing: bool,
    single_page_chunk_ocr: bool,
    single_page_target_tile_pixels: int,
    single_page_max_tiles: int,
    single_page_min_tiles: int,
    single_page_overlap_ratio: float,
) -> Dict:
    doc_id = item["doc_id"]
    page_index = item["page_index"]
    num_pages = int(item.get("num_pages") or 0)
    output_path = output_dir / f"{sanitize_doc_id(doc_id)}_{page_index}.md"

    if skip_existing and output_path.exists():
        return {
            "status": "skipped",
            "doc_id": doc_id,
            "page_index": page_index,
            "output_path": str(output_path),
        }

    image_bytes = load_image_bytes(item["document_item"])
    last_error: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        try:
            full_page_result = request_ocr_result(
                image_bytes=image_bytes,
                api_url=api_url,
                token=token,
                timeout=timeout,
            )
            ocr_result = prefix_ocr_assets(
                markdown_text=full_page_result["markdown_text"],
                markdown_images=full_page_result["markdown_images"],
                asset_prefix="full_page",
            )
            tile_count = 0
            ocr_mode = "full_page"

            if single_page_chunk_ocr and num_pages == 1:
                chunked_result = request_single_page_chunked_ocr_result(
                    image_bytes=image_bytes,
                    api_url=api_url,
                    token=token,
                    timeout=timeout,
                    target_tile_pixels=single_page_target_tile_pixels,
                    max_tiles=single_page_max_tiles,
                    min_tiles=single_page_min_tiles,
                    overlap_ratio=single_page_overlap_ratio,
                )
                merged_markdown_text = merge_markdown_texts(
                    primary_texts=[chunked_result["markdown_text"]],
                    supplement_texts=[ocr_result["markdown_text"]],
                )
                ocr_result = {
                    "markdown_text": merged_markdown_text or ocr_result["markdown_text"],
                    "markdown_images": {
                        **chunked_result["markdown_images"],
                        **ocr_result["markdown_images"],
                    },
                }
                tile_count = int(chunked_result.get("tile_count") or 0)
                ocr_mode = "single_page_chunked"

            path_mapping = save_markdown_images(
                output_dir=output_dir,
                doc_id=doc_id,
                page_index=page_index,
                markdown_images=ocr_result["markdown_images"],
                timeout=timeout,
            )
            markdown_text = rewrite_markdown_asset_paths(
                markdown_text=ocr_result["markdown_text"],
                path_mapping=path_mapping,
            )
            save_markdown(
                output_dir=output_dir,
                doc_id=doc_id,
                page_index=page_index,
                markdown_text=markdown_text,
            )
            return {
                "status": "success",
                "doc_id": doc_id,
                "page_index": page_index,
                "output_path": str(output_path),
                "image_count": len(path_mapping),
                "ocr_mode": ocr_mode,
                "tile_count": tile_count,
            }
        except Exception as exc:  # pragma: no cover - external API
            last_error = exc
            if attempt < max_retries:
                time.sleep(min(2 * attempt, 5))

    return {
        "status": "failed",
        "doc_id": doc_id,
        "page_index": page_index,
        "output_path": str(output_path),
        "error": str(last_error),
    }


def run(args: argparse.Namespace) -> None:
    input_path = Path(args.input_path)
    output_dir = Path(args.output_dir)

    print(f"Reading parquet from: {input_path}")
    print(f"Saving markdown to: {output_dir}")

    processed = 0
    succeeded = 0
    skipped = 0
    failed = 0

    def handle_result(result: Dict) -> None:
        nonlocal processed, succeeded, skipped, failed
        processed += 1

        if result["status"] == "success":
            succeeded += 1
            print(
                f"[{processed}] success: doc_id={result['doc_id']} "
                f"page={result['page_index']} images={result['image_count']} "
                f"mode={result.get('ocr_mode', 'full_page')} "
                f"tiles={result.get('tile_count', 0)} "
                f"-> {result['output_path']}"
            )
        elif result["status"] == "skipped":
            skipped += 1
            print(
                f"[{processed}] skipped: doc_id={result['doc_id']} "
                f"page={result['page_index']}"
            )
        else:
            failed += 1
            print(
                f"[{processed}] failed: doc_id={result['doc_id']} "
                f"page={result['page_index']} error={result['error']}"
            )

    parquet_file = pq.ParquetFile(input_path)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for batch in parquet_file.iter_batches(
            columns=["doc_id", "document"], batch_size=args.batch_size
        ):
            futures = []
            for row in batch.to_pylist():
                doc_id = row.get("doc_id")
                if args.doc_id and doc_id != args.doc_id:
                    continue
                document = row.get("document") or []
                for page_index, document_item in enumerate(document, start=1):
                    if args.page_index is not None and page_index != args.page_index:
                        continue
                    futures.append(
                        executor.submit(
                            process_image,
                            item={
                                "doc_id": doc_id,
                                "page_index": page_index,
                                "num_pages": len(document),
                                "document_item": document_item,
                            },
                            output_dir=output_dir,
                            api_url=args.api_url,
                            token=args.token,
                            timeout=args.timeout,
                            max_retries=args.max_retries,
                            skip_existing=args.skip_existing,
                            single_page_chunk_ocr=args.single_page_chunk_ocr,
                            single_page_target_tile_pixels=args.single_page_target_tile_pixels,
                            single_page_max_tiles=args.single_page_max_tiles,
                            single_page_min_tiles=args.single_page_min_tiles,
                            single_page_overlap_ratio=args.single_page_overlap_ratio,
                        )
                    )

            for future in as_completed(futures):
                handle_result(future.result())

    print(
        "Finished OCR extraction. "
        f"processed={processed}, succeeded={succeeded}, skipped={skipped}, failed={failed}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_path",
        type=str,
        default=str(resolve_default_input_path()),
        help="Path to parquet file containing doc_id and document columns.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="ocr_results",
        help="Directory for OCR markdown outputs.",
    )
    parser.add_argument(
        "--api_url",
        type=str,
        default=DEFAULT_API_URL,
        help="OCR service API URL.",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=DEFAULT_TOKEN,
        help="OCR service token.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=180,
        help="HTTP timeout in seconds.",
    )
    parser.add_argument(
        "--max_retries",
        type=int,
        default=3,
        help="Max retries for each image OCR request.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Parquet batch size when streaming rows.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Concurrent OCR requests per parquet batch.",
    )
    parser.add_argument(
        "--doc_id",
        type=str,
        default=None,
        help="Only process a specific doc_id.",
    )
    parser.add_argument(
        "--page_index",
        type=int,
        default=None,
        help="Only process a specific 1-based page index within the document.",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        default=True,
        help="Skip output files that already exist.",
    )
    parser.add_argument(
        "--no_skip_existing",
        action="store_false",
        dest="skip_existing",
        help="Re-run OCR even if the markdown file already exists.",
    )
    parser.add_argument(
        "--single_page_chunk_ocr",
        action="store_true",
        default=True,
        help="Run top-to-bottom tiled OCR for single-page documents, then merge back into one markdown file.",
    )
    parser.add_argument(
        "--no_single_page_chunk_ocr",
        action="store_false",
        dest="single_page_chunk_ocr",
        help="Disable top-to-bottom tiled OCR for single-page documents.",
    )
    parser.add_argument(
        "--single_page_target_tile_pixels",
        type=int,
        default=DEFAULT_SINGLE_PAGE_TARGET_TILE_PIXELS,
        help="Target pixel budget for each single-page OCR tile.",
    )
    parser.add_argument(
        "--single_page_max_tiles",
        type=int,
        default=DEFAULT_SINGLE_PAGE_MAX_TILES,
        help="Maximum tile count for single-page OCR.",
    )
    parser.add_argument(
        "--single_page_min_tiles",
        type=int,
        default=DEFAULT_SINGLE_PAGE_MIN_TILES,
        help="Minimum tile count for single-page OCR.",
    )
    parser.add_argument(
        "--single_page_overlap_ratio",
        type=float,
        default=DEFAULT_SINGLE_PAGE_OVERLAP_RATIO,
        help="Overlap ratio between adjacent single-page OCR tiles.",
    )
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
