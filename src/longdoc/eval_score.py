import re
from typing import Dict, List

from src.libs import Processor
from src.eval.eval_score import eval_score, eval_acc_and_f1, show_results


class EvalProcessor(Processor):
    """评估处理器"""

    def __init__(self, args, **kwargs):
        super().__init__(args, **kwargs)
        
        with open(self.args.extractor_prompt_path, "r", encoding="utf-8") as f:
            self.extractor_prompt = f.read()
    
    def process_message(self, task: Dict) -> List[Dict]:
        """构建评估消息"""
        question = task["question"]
        output = task["response"]
        messages=[
            {
                "role": "user",
                "content": self.extractor_prompt,
            },
            {
                "role": "assistant",
                "content": "\n\nQuestion:{}\nAnalysis:{}\n".format(question, output)
            }
        ]
        return messages
    
    def process_task(self, task: Dict):
        """处理单个任务"""
        caller, _ = self.get_caller(self.base_urls, ["openai"]*len(self.base_urls))

        messages = self.process_message(task)
        response = caller(messages, process_message=False, temperature=0.0, max_completion_tokens=1024)
        extracted_res = response["answer"]
        task["extracted_res"] = extracted_res
        try:
            pred_ans = extracted_res.split("Answer format:")[0].split("Extracted answer:")[1].strip()
            score = eval_score(task["answer"], pred_ans, task["answer_format"])
        except:
            print("Failed to extract")
            pred_ans = "Failed to extract"
            score = 0.0
        task["pred"] = pred_ans
        task["score"] = score

        return self.return_output(True, task)


if __name__ == "__main__":
    parser = EvalProcessor.get_parser()
    
    parser.add_argument("--input", type=str, default="./data/eval_samples.jsonl", help="Path to the jsonl file with evaluation samples")
    parser.add_argument("--output", type=str, default="./outputs/eval_results.jsonl", help="Path to save evaluation results")
    parser.add_argument("--extractor_prompt_path", type=str, default="src/eval/prompt_for_answer_extraction.md")
    parser.add_argument(
        "--base_urls",
        type=str,
        nargs="+",
        default=["http://127.0.0.1:8080/v1"],
        help="One or more OpenAI-compatible API base URLs",
    )
    parser.add_argument("--load_balance_strategy", type=str, default="balance", help="Load balancing strategy: 'balance' or 'random'")
    parser.add_argument("--per_url_concurrency", type=str, default="8", help="Either a single int (same limit for all urls) or comma-separated list matching base_urls length")
    
    args = parser.parse_args()
    processor = EvalProcessor(args)
    
    data = processor.read_jsonline(args.input)
    results = processor(data)
    
    acc, f1 = eval_acc_and_f1(results)
    print(f"Avg acc: {acc}")
    print(f"Avg f1: {f1}")
    
    json_path = args.output.replace('.jsonl', '.json')
    processor.write_json(json_path, results)
    show_results(results, show_path=re.sub(r"\.jsonl$", ".txt", args.output))
