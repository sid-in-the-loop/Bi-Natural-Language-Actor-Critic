import os
import pandas as pd
from datasets import load_dataset
import argparse

def prepare_dapo(output_dir):
    print("🚀 Preparing DAPO dataset...")
    os.makedirs(output_dir, exist_ok=True)
    dataset = load_dataset("open-r1/DAPO-Math-17k-Processed", split="train")
    df = dataset.to_pandas()
    output_path = os.path.join(output_dir, "train.parquet")
    df.to_parquet(output_path)
    print(f"✅ DAPO dataset saved to {output_path}")

def prepare_math500(output_dir):
    print("🚀 Preparing MATH-500 dataset...")
    os.makedirs(output_dir, exist_ok=True)
    dataset = load_dataset("HuggingFaceH4/MATH-500", split="test")
    def format_math500(example):
        prompt = example['problem']
        source_prompt = [
            {"role": "user", "content": f"Solve the following math problem step by step. The last line of your response should be of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n{prompt}\n\nRemember to put your answer on its own line after \"Answer:\"."}
        ]
        return {
            "source_prompt": source_prompt,
            "prompt": prompt,
            "reward_model": {"ground_truth": example['answer']},
            "data_source": "math_dapo"
        }
    dataset = dataset.map(format_math500)
    df = dataset.to_pandas()
    output_path = os.path.join(output_dir, "test.parquet")
    df.to_parquet(output_path)
    print(f"✅ MATH-500 dataset saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare datasets for BiNAC training and evaluation.")
    parser.add_argument("--dapo_dir", type=str, default="data/math/dapo", help="Directory for DAPO dataset")
    parser.add_argument("--math500_dir", type=str, default="data/math/math500", help="Directory for MATH-500 dataset")
    args = parser.parse_args()
    prepare_dapo(args.dapo_dir)
    prepare_math500(args.math500_dir)
