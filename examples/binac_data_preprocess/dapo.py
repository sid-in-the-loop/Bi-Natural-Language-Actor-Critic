"""Preprocess the DAPO-Math-17k training set to the Bi-NAC parquet schema."""

import argparse
import os

import datasets


INSTRUCTION = (
    "Solve the following math problem step by step. The last line of your response "
    "should be of the form Answer: $Answer (without quotes) where $Answer is the "
    "answer to the problem.\n\n{problem}\n\nRemember to put your answer on its own "
    'line after "Answer:".'
)


def _row(example, idx):
    problem = example.get("problem") or example.get("question") or example.get("prompt")
    if isinstance(problem, list):
        # Already a chat-template list; take the user content.
        problem = next((m.get("content", "") for m in problem if m.get("role") == "user"), "")
    answer = example.get("answer") or example.get("solution") or ""

    return {
        "data_source": "open-r1/DAPO-Math-17k-Processed",
        "prompt": [{"role": "user", "content": INSTRUCTION.format(problem=problem)}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": answer},
        "extra_info": {"split": "train", "index": idx, "raw_question": problem, "raw_answer": answer},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default="data/math/dapo")
    args = parser.parse_args()

    os.makedirs(args.local_dir, exist_ok=True)

    dataset = datasets.load_dataset("open-r1/DAPO-Math-17k-Processed", split="train")
    dataset = dataset.map(_row, with_indices=True)
    dataset.to_parquet(os.path.join(args.local_dir, "train.parquet"))
    print(f"DAPO train set written to {args.local_dir}/train.parquet ({len(dataset)} rows)")
