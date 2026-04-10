### ARGUS: Agentic Retrieval and Grounded Understanding System for DocVQA

**Step 1: OCR Extraction**
Extract OCR information and generate a Markdown file. For a single-page large document, the system performs vertical chunking in a “top-to-bottom” order, then merges the chunks sequentially. For multi-page documents, it directly processes them as is.

```
PYTHONPATH=. python -u src/longdoc/extract_ocr.py \
--input_path data/test.parquet \
--output_dir ocr_results
```

**Step 2: Embedding Generation and Caching**
Use qwen3-embedding to generate embeddings for images.

```
    PYTHONPATH=. python -u src/longdoc/retriever_new.py \
        --input_path data/test.parquet \
        --ocr_dir ocr_results \
        --output_path outputs/retrieval_topk/results_chunk_bm25.jsonl \
        --api_key $DASHSCOPE_API_KEY \
```

**Step 3: Question Answering**

For Gemini 3.1 Pro, use the following command:

```
PYTHONPATH=. python -u src/longdoc/docvqa_retrieval_api_openrouter_agent.py \
        --input_path data/test.parquet \
        --retrieval_path outputs/retrieval_topk/results_chunk_bm25.jsonl \
        --ocr_dir ocr_results \
        --output outputs/docvqa_retrieval_api_openrouter_agent/results.jsonl
```

For Qwen3.5 27B, use the following command:

```
PYTHONPATH=. python -u src/longdoc/docvqa_retrieval_api.py \
        --input_path data/test.parquet \
        --retrieval_path outputs/retrieval_topk/results_chunk_bm25.jsonl \
        --ocr_dir ocr_results \
        --output outputs/docvqa_retrieval_test/results_v5_27b.jsonl
```

For Qwen3VL 8B, use the following command:

```
PYTHONPATH=. python -u src/longdoc/docvqa_retrieval_api.py \
        --input_path data/test.parquet \
        --retrieval_path outputs/retrieval_topk/results_chunk_bm25.jsonl \
        --ocr_dir ocr_results \
        --output outputs/docvqa_retrieval_test/results_v6_8b.jsonl
```


