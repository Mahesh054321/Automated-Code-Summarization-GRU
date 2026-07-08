"""
Train a GRU encoder-decoder (with attention) model for code -> summary
generation.

Usage:
    python src/train.py \
        --train_file data/sample_data.jsonl \
        --val_file data/sample_data.jsonl \
        --epochs 20 --batch_size 8 --save_path checkpoints/best_model.pt
"""

import argparse
import os
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import (Vocab, load_jsonl, CodeSummaryDataset, collate_batch,
                      simple_tokenize, PAD_IDX)
from model import Encoder, Decoder, Seq2Seq


def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)


def build_vocabs(examples, min_freq=1):
    src_vocab = Vocab(min_freq=min_freq)
    tgt_vocab = Vocab(min_freq=min_freq)
    src_vocab.build([simple_tokenize(ex["code"]) for ex in examples])
    tgt_vocab.build([simple_tokenize(ex["docstring"]) for ex in examples])
    return src_vocab, tgt_vocab


def train_one_epoch(model, loader, optimizer, criterion, device, clip=1.0, teacher_forcing_ratio=0.5):
    model.train()
    epoch_loss = 0.0
    for src, tgt, src_lengths, _ in loader:
        src, tgt = src.to(device), tgt.to(device)
        optimizer.zero_grad()

        # decoder predicts tgt[:, 1:] (shifted by one, skipping <sos>)
        output = model(src, src_lengths, tgt=tgt[:, :-1], teacher_forcing_ratio=teacher_forcing_ratio)
        output_dim = output.shape[-1]

        output = output.reshape(-1, output_dim)
        target = tgt[:, 1:].reshape(-1)

        loss = criterion(output, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()

        epoch_loss += loss.item()
    return epoch_loss / len(loader)


@torch.no_grad()
def evaluate_loss(model, loader, criterion, device):
    model.eval()
    epoch_loss = 0.0
    for src, tgt, src_lengths, _ in loader:
        src, tgt = src.to(device), tgt.to(device)
        output = model(src, src_lengths, tgt=tgt[:, :-1], teacher_forcing_ratio=0.0)
        output_dim = output.shape[-1]
        output = output.reshape(-1, output_dim)
        target = tgt[:, 1:].reshape(-1)
        loss = criterion(output, target)
        epoch_loss += loss.item()
    return epoch_loss / len(loader)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", type=str, default="data/sample_data.jsonl")
    parser.add_argument("--val_file", type=str, default="data/sample_data.jsonl")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--emb_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min_freq", type=int, default=1)
    parser.add_argument("--save_path", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_examples = load_jsonl(args.train_file)
    val_examples = load_jsonl(args.val_file)

    src_vocab, tgt_vocab = build_vocabs(train_examples, min_freq=args.min_freq)
    print(f"Source vocab size: {len(src_vocab)} | Target vocab size: {len(tgt_vocab)}")

    train_ds = CodeSummaryDataset(train_examples, src_vocab, tgt_vocab)
    val_ds = CodeSummaryDataset(val_examples, src_vocab, tgt_vocab)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)

    encoder = Encoder(len(src_vocab), emb_dim=args.emb_dim, hidden_dim=args.hidden_dim).to(device)
    decoder = Decoder(len(tgt_vocab), emb_dim=args.emb_dim, hidden_dim=args.hidden_dim).to(device)
    model = Seq2Seq(encoder, decoder, device).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    best_val_loss = float("inf")

    for epoch in tqdm(range(1, args.epochs + 1), desc="Training"):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = evaluate_loss(model, val_loader, criterion, device)

        print(f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "src_vocab": src_vocab.token2idx,
                "tgt_vocab": tgt_vocab.token2idx,
                "args": vars(args),
            }, args.save_path)
            print(f"  -> Saved new best model to {args.save_path}")

    print("Training complete.")


if __name__ == "__main__":
    main()
