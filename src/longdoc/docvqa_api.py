"""
使用 DashScope 商业 API 运行 DocVQA。

默认调用 qwen3-vl-8b-thinking，并复用 Processor 的多进程、重试和落盘逻辑。

使用方法:
    PYTHONPATH=. python -u src/longdoc/docvqa_api.py \
        --input_path data/test.parquet \
        --output outputs/docvqa_api_test/results.jsonl
"""

import os
import re
import json
import argparse
import base64
from io import BytesIO
from typing import Dict, List

import pandas as pd
from PIL import Image
from openai import OpenAI

from src.libs import Processor
from src.DocVQA.eval_utils import get_evaluation_prompt


def load_parquet_samples(parquet_path: str) -> List[Dict]:
    """从 parquet 文件加载样本。"""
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


def encode_image_to_data_url(image_file) -> str:
    """将图片字节或 PIL Image 编码为 data URL。"""
    if isinstance(image_file, bytes):
        image = Image.open(BytesIO(image_file))
    elif isinstance(image_file, Image.Image):
        image = image_file
    elif isinstance(image_file, str):
        image = Image.open(image_file)
    else:
        raise ValueError(f"Unsupported image type: {type(image_file)}")

    if image.mode != "RGB":
        image = image.convert("RGB")

    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def extract_final_answer(answer_text: str) -> str:
    """从模型回复中提取最终答案。"""
    answer = answer_text.strip()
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
    return answer


class DocVQAAPIProcessor(Processor):
    """基于 DashScope 商业 API 的 DocVQA 处理器。"""

    def __init__(self, args, **kwargs):
        super().__init__(args, **kwargs)
        self.api_key = args.api_key
        self.base_url = args.base_url
        self.model = args.model
        self.enable_thinking = not args.disable_thinking
        self._client = None

    def get_client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
            )
        return self._client

    def process_sample(self, sample: Dict) -> List[Dict]:
        """将文档页和问题组装成 OpenAI messages。"""
        content = []
        for image_bytes in sample["document"][: self.args.max_pages]:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": encode_image_to_data_url(image_bytes),
                    },
                }
            )
        content.append(
            {
                "type": "text",
                "text": sample["question"],
            }
        )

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
        """非流式调用 qwen3-vl-8b-thinking，直接获取完整结果。"""
        extra_body = {
            "enable_thinking": self.enable_thinking,
        }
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

        return {
            "thinking": reasoning_content.strip(),
            "answer": answer_content.strip(),
            "finish_reason": finish_reason,
        }

    def process_task(self, task: Dict):
        """处理单个样本。"""
        if task.get("response") and task.get("status") == "success":
            return self.return_output(True, task)

        messages = self.process_sample(task)
        response = self.call_qwen_api(messages)

        if response["finish_reason"] != "stop":
            print(
                f"Incomplete response\nfinish_reason: {response['finish_reason']}, retrying..."
            )
            return self.return_output(False, task)

        task["full_answer"] = response["answer"]
        task["thinking"] = response.get("thinking", "")
        task["status"] = "success"
        task["answer"] = extract_final_answer(response["answer"])
        task.pop("document", None)

        return self.return_output(True, task)


if __name__ == "__main__":
    parser = Processor.get_parser()

    parser.add_argument("--input_path", type=str, default="./data/val.parquet")
    parser.add_argument("--output", type=str, default="outputs/docvqa_api/results.jsonl")
    parser.add_argument(
        "--api_key",
        type=str,
        default=os.getenv("DASHSCOPE_API_KEY"),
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
        default="qwen3-vl-8b-thinking",
        help="DashScope model name",
    )
    parser.add_argument("--load_balance_strategy", type=str, default="random")
    parser.add_argument("--per_url_concurrency", type=str, default="1")
    parser.add_argument("--max_pages", type=int, default=120, help="最多发送多少页图像")
    parser.add_argument("--max_tokens", type=int, default=None)
    parser.add_argument("--max_completion_tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--thinking_budget", type=int, default=81920)
    parser.add_argument("--disable_thinking", action="store_true", default=False)

    args = parser.parse_args()
    args.base_urls = [args.base_url]

    if not args.api_key:
        raise ValueError("Missing DashScope API key. Please set DASHSCOPE_API_KEY or pass --api_key.")

    processor = DocVQAAPIProcessor(args)

    print(f"Loading parquet data from {args.input_path}...")
    samples = load_parquet_samples(args.input_path)
    print(f"Loaded {len(samples)} samples")

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    results = processor(samples)

    results_answer = []
    for res in results:
        results_answer.append(
            {
                "question_id": res["question_id"],
                "answer": res.get("answer", ""),
                "full_answer": res.get("full_answer", ""),
            }
        )

    json_path = args.output.replace(".jsonl", ".json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_answer, f, ensure_ascii=False, indent=4)

    print(f"Results saved to: {args.output}")
