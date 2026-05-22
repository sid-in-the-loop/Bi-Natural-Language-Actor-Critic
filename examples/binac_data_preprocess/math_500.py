"""Preprocess the MATH-500 eval set to the Bi-NAC parquet schema."""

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
    return {
        "data_source": "HuggingFaceH4/MATH-500",
        "prompt": [{"role": "user", "content": INSTRUCTION.format(problem=example["problem"])}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": example["answer"]},
        "extra_info": {"split": "test", "index": idx, "raw_problem": example["problem"]},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default="data/math/math500")
    args = parser.parse_args()

    os.makedirs(args.local_dir, exist_ok=True)

    dataset = datasets.load_dataset("HuggingFaceH4/MATH-500", split="test")
    dataset = dataset.map(_row, with_indices=True)
    dataset.to_parquet(os.path.join(args.local_dir, "test.parquet"))
    print(f"MATH-500 test set written to {args.local_dir}/test.parquet ({len(dataset)} rows)")
