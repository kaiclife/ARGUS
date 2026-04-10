"""
使用 Processor 基类实现的长文档处理示例

使用方法:
    python src/longdoc_baseline.py \
        --output_name qwen3vl4b_instruct \
        --base_urls 10.244.104.209:8080 10.244.104.204:8080 \
        --per_url_concurrency 8 \
        --num_worker 8
"""

import os
import re
import json
import argparse
import base64
import pandas as pd
from io import BytesIO
from typing import Dict, List

import fitz
from PIL import Image

from src.libs import Processor
from src.DocVQA.eval_utils import get_evaluation_prompt


def load_parquet_samples(parquet_path: str) -> List[Dict]:
    """从 parquet 文件加载样本"""
    df = pd.read_parquet(parquet_path)
    samples = []

    for _, row in df.iterrows():
        questions = row["questions"]
        answers = row["answers"]

        # questions['question'] 和 answers['answer'] 是 numpy 数组
        question_ids = questions["question_id"]
        question_list = questions["question"]
        answer_list = answers["answer"]

        # 每个文档可能有多个问题
        for idx, (q_id, q_text, a_text) in enumerate(zip(question_ids, question_list, answer_list)):
            samples.append({
                "id": f"{row['doc_id']}_{q_id}",
                "doc_id": row["doc_id"],
                "doc_category": row["doc_category"],
                "question_id": q_id,
                "question": q_text,
                "answer_gt": a_text,
                "document": [r["bytes"] for r in row["document"]],  # 引用整个文档（不要复制，节省内存）
            })

    return samples


class LongDocProcessor(Processor):
    """长文档处理器"""

    def __init__(self, args, **kwargs):
        super().__init__(args, **kwargs)

    def process_sample(self, sample: Dict) -> List[Dict]:
        """处理样本，将 PDF 转换为图片并编码为 base64，构建消息"""
        question = sample["question"]

        # 构建多模态消息
        content_list = []
        for image_path in sample["document"]:
            content_list.append({
                "type": "image",
                "image": image_path
            })
        content_list.append({
            "type": "text",
            "text": question,
        })

        return content_list

    def process_task(self, task: Dict):
        """处理单个任务"""
        # 跳过已处理成功的样本
        if task.get("response") and task.get("status") == "success":
            return self.return_output(True, task)

        # 准备消息
        content_list = self.process_sample(task)
        
        # debug
        # task.pop("document", None)  # 删除 document 字段，避免输出过大
        # task["answer"] = ""
        # task["full_answer"] = ""
        # task["thinking"] = ""
        # return self.return_output(True, task)

        # 获取负载均衡客户端
        caller, _ = self.get_caller(self.base_urls, ["openai"], is_thinking=self.args.is_thinking)

        # 调用 API
        response = caller(
            content_list,
            process_message=True,
            max_tokens=self.args.max_tokens,
            max_completion_tokens=self.args.max_completion_tokens,
            temperature=self.args.temperature,
            system_prompt=get_evaluation_prompt()
        )

        # 检查是否完成
        if response["finish_reason"] != "stop":
            print(f"Incomplete response\nfinish_reason: {response['finish_reason']}, retrying...")
            return self.return_output(False, task)

        task["full_answer"] = response["answer"]
        task["thinking"] = response.get("thinking", "")
        task["status"] = "success"

        # 从响应中提取答案，支持多种格式
        answer = response["answer"].strip()
        
        # 尝试多种答案标记格式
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
                answer = match.group(1).strip()
                break
        task["answer"] = answer
        task.pop("document", None)  # 删除 document 字段

        return self.return_output(True, task)


if __name__ == "__main__":
    parser = LongDocProcessor.get_parser()

    # 添加长文档处理特有的参数
    parser.add_argument("--input_path", type=str, default="./data/val.parquet")
    parser.add_argument("--output", type=str, default="outputs/longdoc_baseline/results.jsonl")
    parser.add_argument(
        "--base_urls",
        type=str,
        nargs="+",
        default=["http://127.0.0.1:8080/v1"],
        help="One or more OpenAI-compatible API base URLs",
    )
    parser.add_argument("--load_balance_strategy", type=str, default="balance", help="Load balancing strategy: 'balance' or 'random'")
    parser.add_argument("--per_url_concurrency", type=str, default="8", help="Either a single int (same limit for all urls) or comma-separated list matching base_urls length")
    parser.add_argument("--is_thinking", action='store_true', default=False, help="是否是thinking模型")
    parser.add_argument("--max_pages", type=int, default=120, help="最大处理PDF页数")
    parser.add_argument("--resolution", type=int, default=144, help="PDF转图片的DPI")
    parser.add_argument("--max_tokens", type=int, default=None)
    parser.add_argument("--max_completion_tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.7)

    args = parser.parse_args()

    # 创建处理器
    processor = LongDocProcessor(args)

    # 从 parquet 加载数据
    print(f"Loading parquet data from {args.input_path}...")
    samples = load_parquet_samples(args.input_path)
    print(f"Loaded {len(samples)} samples")

    # 创建输出目录
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # 处理任务
    results = processor(samples)

    # 保存 JSON 结果
    results_answer = []
    for res in results:
        results_answer.append({
            "question_id": res["question_id"],
            "answer": res.get("answer", ""),
            "full_answer": res.get("full_answer", ""),
        })
    json_path = args.output.replace('.jsonl', '.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results_answer, f, ensure_ascii=False, indent=4)

    print(f"Results saved to: {args.output}")
