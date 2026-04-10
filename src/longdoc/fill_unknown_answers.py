from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List


def is_unknown_answer(answer_text: str | None) -> bool:
    normalized = str(answer_text or "").strip().strip(".").lower()
    return normalized in {"", "unknown", "none", "n/a"}


def load_jsonl(path: str) -> List[Dict]:
    items: List[Dict] = []
    with open(path, "r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def build_submission_rows(results: List[Dict]) -> List[Dict]:
    rows: List[Dict] = []
    for item in results:
        answer = item.get("answer") or "Unknown"
        full_answer = item.get("full_answer") or f"FINAL ANSWER: {answer}"
        rows.append(
            {
                "question_id": item["question_id"],
                "answer": answer,
                "full_answer": full_answer,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Fill Unknown answers in a primary DocVQA result file from a fallback result file."
        )
    )
    parser.add_argument("--primary", required=True, help="Primary result JSONL file.")
    parser.add_argument("--fallback", required=True, help="Fallback result JSONL file.")
    parser.add_argument("--output", required=True, help="Merged output JSONL file.")
    parser.add_argument(
        "--fallback_label",
        default="fallback",
        help="Label stored in merged rows when fallback answers are used.",
    )
    args = parser.parse_args()

    primary_rows = load_jsonl(args.primary)
    fallback_rows = load_jsonl(args.fallback)
    fallback_by_question_id = {item["question_id"]: item for item in fallback_rows}

    merged_rows: List[Dict] = []
    replaced_count = 0

    for primary in primary_rows:
        merged = dict(primary)
        fallback = fallback_by_question_id.get(primary["question_id"])

        if fallback is not None:
            primary_answer = primary.get("answer")
            fallback_answer = fallback.get("answer")
            if is_unknown_answer(primary_answer) and not is_unknown_answer(fallback_answer):
                merged["answer"] = fallback_answer
                merged["full_answer"] = fallback.get("full_answer") or f"FINAL ANSWER: {fallback_answer}"
                merged["merged_from"] = args.fallback_label
                merged["fallback_answer"] = fallback_answer
                replaced_count += 1
            else:
                merged["merged_from"] = "primary"
        else:
            merged["merged_from"] = "primary"

        merged_rows.append(merged)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fout:
        for item in merged_rows:
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")

    submission_path = output_path.with_suffix(".json")
    submission_rows = build_submission_rows(merged_rows)
    with submission_path.open("w", encoding="utf-8") as fout:
        json.dump(submission_rows, fout, ensure_ascii=False, indent=4)

    print(
        f"Merged {len(primary_rows)} rows. "
        f"Replaced {replaced_count} Unknown answers using {args.fallback_label}."
    )
    print(f"JSONL written to {output_path}")
    print(f"JSON written to {submission_path}")


if __name__ == "__main__":
    main()
