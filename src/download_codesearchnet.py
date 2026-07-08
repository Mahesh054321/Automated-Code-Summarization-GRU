"""
Download the CodeSearchNet dataset (Python subset by default) via the
Hugging Face `datasets` library and convert it into the jsonl format
expected by dataset.py / train.py, i.e. one JSON object per line with
"code" and "docstring" fields.

Run this on a machine with internet access (e.g. Google Colab, your own
laptop) -- NOT required if you just want to try the pipeline on the small
bundled data/sample_data.jsonl.

Usage:
    python src/download_codesearchnet.py --language python \
        --out_dir data --train_size 20000 --val_size 2000 --test_size 2000
"""

import argparse
import json
import os

from datasets import load_dataset


def dump_split(dataset_split, path, limit):
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for example in dataset_split:
            code_tokens = example.get("code_tokens") or example.get("func_code_tokens")
            doc_tokens = example.get("docstring_tokens") or example.get("func_documentation_tokens")

            if not code_tokens or not doc_tokens:
                continue

            record = {
                "code": " ".join(code_tokens),
                "docstring": " ".join(doc_tokens),
            }
            f.write(json.dumps(record) + "\n")
            count += 1
            if limit is not None and count >= limit:
                break
    print(f"Wrote {count} examples to {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--language", type=str, default="python",
                         choices=["python", "java", "javascript", "php", "ruby", "go"])
    parser.add_argument("--out_dir", type=str, default="data")
    parser.add_argument("--train_size", type=int, default=20000,
                         help="Max number of training examples to keep (CodeSearchNet is large)")
    parser.add_argument("--val_size", type=int, default=2000)
    parser.add_argument("--test_size", type=int, default=2000)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading CodeSearchNet ({args.language}) from Hugging Face Hub...")
    # 'code_search_net' mirrors the original CodeSearchNet corpus on the HF Hub.
    dataset = load_dataset("code-search-net/code_search_net", args.language)

    dump_split(dataset["train"], os.path.join(args.out_dir, "train.jsonl"), args.train_size)
    dump_split(dataset["validation"], os.path.join(args.out_dir, "val.jsonl"), args.val_size)
    dump_split(dataset["test"], os.path.join(args.out_dir, "test.jsonl"), args.test_size)

    print("Done. You can now run, e.g.:")
    print("  python src/train.py --train_file data/train.jsonl --val_file data/val.jsonl")


if __name__ == "__main__":
    main()
