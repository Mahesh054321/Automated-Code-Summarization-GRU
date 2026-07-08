"""
Generate a natural-language summary/comment for a single code snippet using
a trained checkpoint.

Usage:
    python src/inference.py --checkpoint checkpoints/best_model.pt \
        --code "def add ( a , b ) : return a + b"
"""

import argparse

import torch

from dataset import simple_tokenize
from evaluate import load_model


def summarize(model, src_vocab, tgt_vocab, code, device, max_len=30):
    tokens = simple_tokenize(code)
    src_ids = src_vocab.encode(tokens, add_sos_eos=False)
    src_tensor = torch.tensor([src_ids], dtype=torch.long).to(device)
    src_lengths = torch.tensor([len(src_ids)], dtype=torch.long)

    generated = model.generate(src_tensor, src_lengths, max_len=max_len)
    summary_tokens = tgt_vocab.decode(generated[0])
    return " ".join(summary_tokens)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--code", type=str, required=True,
                         help="Code snippet to summarize (space-separated tokens work best)")
    parser.add_argument("--max_len", type=int, default=30)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, src_vocab, tgt_vocab = load_model(args.checkpoint, device)

    summary = summarize(model, src_vocab, tgt_vocab, args.code, device, max_len=args.max_len)
    print(f"Code   : {args.code}")
    print(f"Summary: {summary}")


if __name__ == "__main__":
    main()
