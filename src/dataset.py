"""
Dataset and vocabulary utilities for code -> comment (summary) generation.

Data format (jsonl): each line is a JSON object with fields:
    "code":      space-tokenized code snippet (string)
    "docstring": space-tokenized natural-language summary (string)

This mirrors the structure of CodeSearchNet, where each example has a
`code_tokens` / `docstring_tokens` (or `code` / `docstring`) pair.
"""

import json
import re
from collections import Counter

import torch
from torch.utils.data import Dataset

PAD_TOKEN = "<pad>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3


def simple_tokenize(text: str):
    """Lightweight tokenizer: lowercases and splits on non-alphanumeric
    boundaries, also splitting camelCase / snake_case identifiers which is
    useful for source code tokens."""
    text = text.strip()
    # split snake_case
    text = text.replace("_", " ")
    # split camelCase -> camel Case
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    tokens = re.findall(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]", text)
    return [t.lower() for t in tokens]


class Vocab:
    def __init__(self, min_freq: int = 1):
        self.min_freq = min_freq
        self.token2idx = {PAD_TOKEN: PAD_IDX, SOS_TOKEN: SOS_IDX,
                           EOS_TOKEN: EOS_IDX, UNK_TOKEN: UNK_IDX}
        self.idx2token = {v: k for k, v in self.token2idx.items()}

    def build(self, token_lists):
        counter = Counter()
        for tokens in token_lists:
            counter.update(tokens)
        for token, freq in counter.items():
            if freq >= self.min_freq and token not in self.token2idx:
                idx = len(self.token2idx)
                self.token2idx[token] = idx
                self.idx2token[idx] = token
        return self

    def encode(self, tokens, add_sos_eos=False):
        ids = [self.token2idx.get(t, UNK_IDX) for t in tokens]
        if add_sos_eos:
            ids = [SOS_IDX] + ids + [EOS_IDX]
        return ids

    def decode(self, ids, strip_special=True):
        tokens = [self.idx2token.get(i, UNK_TOKEN) for i in ids]
        if strip_special:
            tokens = [t for t in tokens if t not in (PAD_TOKEN, SOS_TOKEN, EOS_TOKEN)]
        return tokens

    def __len__(self):
        return len(self.token2idx)


def load_jsonl(path):
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            examples.append(obj)
    return examples


class CodeSummaryDataset(Dataset):
    """Wraps a list of {"code": str, "docstring": str} examples and
    converts them to tensors of token ids using the provided vocabularies."""

    def __init__(self, examples, src_vocab: Vocab, tgt_vocab: Vocab,
                 max_src_len=100, max_tgt_len=30):
        self.examples = examples
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        src_tokens = simple_tokenize(ex["code"])[: self.max_src_len]
        tgt_tokens = simple_tokenize(ex["docstring"])[: self.max_tgt_len - 2]

        src_ids = self.src_vocab.encode(src_tokens, add_sos_eos=False)
        tgt_ids = self.tgt_vocab.encode(tgt_tokens, add_sos_eos=True)

        return torch.tensor(src_ids, dtype=torch.long), torch.tensor(tgt_ids, dtype=torch.long)


def collate_batch(batch):
    """Pads a batch of (src, tgt) tensors to the max length in the batch.
    Returns src, tgt, src_lengths (needed for pack_padded_sequence)."""
    src_seqs, tgt_seqs = zip(*batch)

    src_lengths = torch.tensor([len(s) for s in src_seqs], dtype=torch.long)
    tgt_lengths = torch.tensor([len(t) for t in tgt_seqs], dtype=torch.long)

    max_src = max(src_lengths).item()
    max_tgt = max(tgt_lengths).item()

    src_padded = torch.full((len(batch), max_src), PAD_IDX, dtype=torch.long)
    tgt_padded = torch.full((len(batch), max_tgt), PAD_IDX, dtype=torch.long)

    for i, (s, t) in enumerate(zip(src_seqs, tgt_seqs)):
        src_padded[i, : len(s)] = s
        tgt_padded[i, : len(t)] = t

    return src_padded, tgt_padded, src_lengths, tgt_lengths
