"""
Evaluate a trained model on a test set using corpus-level BLEU score.

Usage:
    python src/evaluate.py --test_file data/sample_data.jsonl --checkpoint checkpoints/best_model.pt
"""

import argparse

import torch
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from torch.utils.data import DataLoader

from dataset import Vocab, load_jsonl, CodeSummaryDataset, collate_batch
from model import Encoder, Decoder, Seq2Seq


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    args = ckpt["args"]

    src_vocab = Vocab()
    src_vocab.token2idx = ckpt["src_vocab"]
    src_vocab.idx2token = {v: k for k, v in src_vocab.token2idx.items()}

    tgt_vocab = Vocab()
    tgt_vocab.token2idx = ckpt["tgt_vocab"]
    tgt_vocab.idx2token = {v: k for k, v in tgt_vocab.token2idx.items()}

    encoder = Encoder(len(src_vocab), emb_dim=args["emb_dim"], hidden_dim=args["hidden_dim"]).to(device)
    decoder = Decoder(len(tgt_vocab), emb_dim=args["emb_dim"], hidden_dim=args["hidden_dim"]).to(device)
    model = Seq2Seq(encoder, decoder, device).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    return model, src_vocab, tgt_vocab


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_file", type=str, default="data/sample_data.jsonl")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_len", type=int, default=30)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, src_vocab, tgt_vocab = load_model(args.checkpoint, device)

    test_examples = load_jsonl(args.test_file)
    test_ds = CodeSummaryDataset(test_examples, src_vocab, tgt_vocab)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)

    references, hypotheses = [], []

    with torch.no_grad():
        for src, tgt, src_lengths, _ in test_loader:
            src = src.to(device)
            generated = model.generate(src, src_lengths, max_len=args.max_len)

            for i in range(src.shape[0]):
                ref_tokens = tgt_vocab.decode(tgt[i].tolist())
                hyp_tokens = tgt_vocab.decode(generated[i])
                references.append([ref_tokens])
                hypotheses.append(hyp_tokens)

    smoothing = SmoothingFunction().method4
    bleu = corpus_bleu(references, hypotheses, smoothing_function=smoothing)
    print(f"Corpus BLEU score: {bleu * 100:.2f}")

    print("\nSample predictions:")
    for i in range(min(5, len(hypotheses))):
        print(f"  Reference : {' '.join(references[i][0])}")
        print(f"  Prediction: {' '.join(hypotheses[i])}")
        print("  ---")


if __name__ == "__main__":
    main()
