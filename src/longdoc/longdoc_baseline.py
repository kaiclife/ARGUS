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
from io import BytesIO
from typing import Dict, List

import fitz
from PIL import Image

from src.libs import Processor


class LongDocProcessor(Processor):
    """长文档处理器"""

    def __init__(self, args, **kwargs):
        super().__init__(args, **kwargs)
    
    def process_sample(self, sample: Dict) -> List[Dict]:
        """处理样本，将 PDF 转换为图片并编码为 base64，构建消息"""
        question = sample["question"]
        doc_name = re.sub(r"\.pdf$", "", sample["doc_id"]).split("/")[-1]

        image_list = []
        with fitz.open(os.path.join(self.args.document_path, sample["doc_id"])) as pdf:
            for index, page in enumerate(pdf[:self.args.max_pages]):
                image_path = f"./data/images/{doc_name}_{index+1}.png"

                # 缓存图片避免重复处理
                if not os.path.exists(image_path):
                    image = page.get_pixmap(dpi=self.args.resolution)
                    image.save(image_path)

                # image = Image.open(image_path)
                # encoded_image = encode_image_to_base64(image)
                image_list.append(image_path)

        # 构建多模态消息
        content_list = []
        for image_path in image_list:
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

        # 获取负载均衡客户端
        caller, _ = self.get_caller(self.base_urls, ["openai"])

        # 调用 API
        response = caller(
            content_list,
            process_message=True,
            max_tokens=self.args.max_tokens,
            max_completion_tokens=self.args.max_completion_tokens,
            temperature=self.args.temperature
        )

        # 检查是否完成
        if response["finish_reason"] != "stop":
            print(f"Incomplete response\nfinish_reason: {response['finish_reason']}, retrying...")
            return self.return_output(False, task)

        task["response"] = response["answer"]
        task["status"] = "success"

        return self.return_output(True, task)


if __name__ == "__main__":
    parser = LongDocProcessor.get_parser()

    # 添加长文档处理特有的参数
    parser.add_argument("--input_path", type=str, default="./data/samples_with_id.json")
    parser.add_argument("--document_path", type=str, default="./data/documents")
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
    parser.add_argument("--max_completion_tokens", type=int, default=32768)
    parser.add_argument("--temperature", type=float, default=0.7)

    args = parser.parse_args()

    # 创建处理器
    processor = LongDocProcessor(args)

    # 读取输入数据
    with open(args.input_path, 'r', encoding='utf-8') as f:
        samples = json.load(f)

    # 创建输出目录
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # 处理任务
    results = processor(samples)

    # 保存 JSON 结果
    json_path = args.output.replace('.jsonl', '.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    print(f"Results saved to: {args.output}")
