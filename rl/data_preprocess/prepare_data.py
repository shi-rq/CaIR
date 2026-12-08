"""Download the paper's datasets from Hugging Face and write verl RL parquet files.

    python rl/data_preprocess/prepare_data.py --out_dir <dir> [--datasets dapo17k_boxed math aime2025 codeforces supergpqa]

Writes <out_dir>/<dataset>/{train,test}.parquet with the columns verl expects: data_source, prompt (chat messages),
ability, reward_model {style, ground_truth}, extra_info.

| dataset       | source                              | split used                       | prompt ends with               |
|---------------|-------------------------------------|----------------------------------|--------------------------------|
| dapo17k_boxed | BytedTsinghua-SIA/DAPO-Math-17k     | train (math training set)        | \\boxed{} instruction           |
| math          | DigitalLearningGmbH/MATH-lighteval  | test, 5000 problems (math eval)  | \\boxed{} instruction           |
| aime2025      | opencompass/AIME2025 (I + II)       | test, 30 problems                | \\boxed{} instruction           |
| codeforces    | open-r1/codeforces, verifiable      | train 8338 / test 422            | code block instruction         |
| supergpqa     | m-a-p/SuperGPQA                     | 2000 random test (seed 404), rest train | \\boxed{} option letter  |
"""

import argparse
import json
import os
import re

import datasets
import pandas as pd

BOXED = "Let's think step by step and output the final answer within \\boxed{}."


def dapo17k_boxed():
    """DAPO-Math-17k with its answer-format line replaced by the \\boxed{} instruction, deduplicated by prompt."""
    ds = datasets.load_dataset("BytedTsinghua-SIA/DAPO-Math-17k", "default")["train"]
    old_instruction = '\n\nRemember to put your answer on its own line after "Answer:".'

    def process(example, idx):
        extra_info = dict(example.get("extra_info") or {})
        extra_info.setdefault("index", idx)
        example["extra_info"] = extra_info
        example["prompt"] = [
            {**m, "content": m["content"].replace(old_instruction, " " + BOXED)} if m.get("role") == "user" else dict(m)
            for m in example["prompt"]
        ]
        return example

    ds = ds.map(process, with_indices=True)
    # the dataset repeats each prompt many times
    # (https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k/discussions/4)
    seen, keep = set(), []
    for i, prompt in enumerate(ds["prompt"]):
        key = re.sub(r"\s+", " ", " ".join(m.get("content", "") for m in prompt)).strip()
        if key not in seen:
            seen.add(key)
            keep.append(i)
    return {"train": ds.select(keep)}


def math():
    from verl.utils.reward_score.math_reward import last_boxed_only_string, remove_boxed

    source = "DigitalLearningGmbH/MATH-lighteval"  # mirror of lighteval/MATH
    ds = datasets.load_dataset(source)

    def make(split):
        def process(example, idx):
            return {
                "data_source": source,
                "prompt": [{"role": "user", "content": example.pop("problem") + " " + BOXED}],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": remove_boxed(last_boxed_only_string(example.pop("solution")))},
                "extra_info": {"split": split, "index": idx},
            }

        return process

    return {split: ds[split].map(make(split), with_indices=True) for split in ("train", "test")}


def aime2025():
    source = "opencompass/AIME2025"
    ds = datasets.concatenate_datasets(
        [datasets.load_dataset(source, part, split="test") for part in ("AIME2025-I", "AIME2025-II")]
    )

    def process(example, idx):
        return {
            "data_source": source,
            "prompt": [{"role": "user", "content": example.pop("question") + " " + BOXED}],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": example.pop("answer")},
            "extra_info": {"split": "test", "index": idx},
        }

    return {"test": ds.map(process, with_indices=True)}


def codeforces():
    """Problems of the verifiable subset that have official tests; correct = passes all of them."""
    ds = datasets.load_dataset("open-r1/codeforces", name="verifiable")
    instruction = (
        "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the "
        "sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, "
        "it reads the inputs, runs the algorithm and writes output to STDOUT."
    )

    def convert(split):
        rows = []
        for idx, ex in enumerate(ds[split]):
            tests = ex.get("official_tests") or []
            if not tests:
                continue
            question = (
                f"Title: {ex.get('title', 'Problem')}\n\nDescription:\n{ex.get('description', '')}\n\n"
                f"Input Format:\n{ex.get('input_format', '')}\n\nOutput Format:\n{ex.get('output_format', '')}"
            )
            user = (
                "You will be given a programming question and will generate a correct Python program that matches "
                f"the specification and passes all tests.\n\nQuestion:\n{question}\n\n{instruction}\n"
                "```python\n# YOUR CODE HERE\n```\n"
            )
            rows.append(
                {
                    "data_source": "codeforces",
                    "prompt": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": user}],
                    "ability": "code",
                    "reward_model": {
                        "style": "code",
                        "ground_truth": json.dumps(
                            {"inputs": [t["input"] for t in tests], "outputs": [t["output"] for t in tests]}
                        ),
                    },
                    "extra_info": {
                        "split": split,
                        "index": idx,
                        "problem_id": ex.get("id"),
                        "rating": None if ex.get("rating") is None else float(ex["rating"]),
                        "tags": ex.get("tags", []),
                    },
                }
            )
        return pd.DataFrame(rows)  # datasets.Dataset.from_list overflows on the large test-case strings

    return {split: convert(split) for split in ("train", "test")}


def supergpqa():
    source = "m-a-p/SuperGPQA"
    ds = datasets.load_dataset(source, split="train").shuffle(seed=404)
    n_test = 2000

    def make(split):
        def process(example, idx):
            options = "\n".join(f"{letter}. {opt}" for letter, opt in zip("ABCDEFGHIJ", example["options"]))
            user = (
                f"Question:\n{example['question']}\n\nOptions:\n{options}\n\n"
                "Please think step by step and output the final answer letter within \\boxed{}."
            )
            return {
                "data_source": source,
                "prompt": [{"role": "user", "content": user}],
                "ability": "reasoning",
                "reward_model": {"style": "rule", "ground_truth": example["answer_letter"]},
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "uuid": example.get("uuid"),
                    "discipline": example.get("discipline"),
                    "field": example.get("field"),
                    "difficulty": example.get("difficulty"),
                },
            }

        return process

    parts = {"test": ds.select(range(n_test)), "train": ds.select(range(n_test, len(ds)))}
    return {s: d.map(make(s), with_indices=True, remove_columns=ds.column_names) for s, d in parts.items()}


BUILDERS = {"dapo17k_boxed": dapo17k_boxed, "math": math, "aime2025": aime2025, "codeforces": codeforces, "supergpqa": supergpqa}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--datasets", nargs="+", default=list(BUILDERS), choices=list(BUILDERS))
    args = ap.parse_args()
    for name in args.datasets:
        out = os.path.join(os.path.expanduser(args.out_dir), name)
        os.makedirs(out, exist_ok=True)
        for split, ds in BUILDERS[name]().items():
            path = os.path.join(out, f"{split}.parquet")
            if isinstance(ds, pd.DataFrame):
                ds.to_parquet(path, row_group_size=100)  # small row groups: readable despite the large test cases
            else:
                ds.to_parquet(path)
            print(f"{name}/{split}.parquet: {len(ds)} rows", flush=True)
