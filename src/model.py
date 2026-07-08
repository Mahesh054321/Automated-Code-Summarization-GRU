"""
GRU-based sequence-to-sequence model with Bahdanau (additive) attention
for code -> comment (summary) generation.
"""

import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import PAD_IDX, SOS_IDX, EOS_IDX


class Encoder(nn.Module):
    def __init__(self, vocab_size, emb_dim=256, hidden_dim=512, num_layers=1, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_IDX)
        self.gru = nn.GRU(emb_dim, hidden_dim, num_layers=num_layers,
                           batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_lengths):
        # src: (batch, src_len)
        embedded = self.dropout(self.embedding(src))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, src_lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_outputs, hidden = self.gru(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_outputs, batch_first=True)
        # outputs: (batch, src_len, hidden_dim * 2)

        # combine the final forward/backward hidden states of the last layer
        hidden_fwd = hidden[-2, :, :]
        hidden_bwd = hidden[-1, :, :]
        hidden_cat = torch.cat((hidden_fwd, hidden_bwd), dim=1)
        hidden_combined = torch.tanh(self.fc(hidden_cat)).unsqueeze(0)  # (1, batch, hidden_dim)

        return outputs, hidden_combined


class Attention(nn.Module):
    """Bahdanau additive attention over encoder outputs."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim * 3, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, decoder_hidden, encoder_outputs, mask):
        # decoder_hidden: (batch, hidden_dim)
        # encoder_outputs: (batch, src_len, hidden_dim * 2)
        src_len = encoder_outputs.shape[1]
        hidden_rep = decoder_hidden.unsqueeze(1).repeat(1, src_len, 1)
        energy = torch.tanh(self.attn(torch.cat((hidden_rep, encoder_outputs), dim=2)))
        attention = self.v(energy).squeeze(2)  # (batch, src_len)
        attention = attention.masked_fill(mask == 0, -1e10)
        return F.softmax(attention, dim=1)


class Decoder(nn.Module):
    def __init__(self, vocab_size, emb_dim=256, hidden_dim=512, num_layers=1, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_IDX)
        self.attention = Attention(hidden_dim)
        self.gru = nn.GRU(emb_dim + hidden_dim * 2, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim * 3 + emb_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_token, hidden, encoder_outputs, mask):
        # input_token: (batch,) single time-step token ids
        input_token = input_token.unsqueeze(1)  # (batch, 1)
        embedded = self.dropout(self.embedding(input_token))  # (batch, 1, emb_dim)

        attn_weights = self.attention(hidden.squeeze(0), encoder_outputs, mask)  # (batch, src_len)
        attn_weights_u = attn_weights.unsqueeze(1)  # (batch, 1, src_len)
        context = torch.bmm(attn_weights_u, encoder_outputs)  # (batch, 1, hidden_dim*2)

        gru_input = torch.cat((embedded, context), dim=2)
        output, hidden = self.gru(gru_input, hidden)

        output = output.squeeze(1)
        context = context.squeeze(1)
        embedded = embedded.squeeze(1)

        prediction = self.fc_out(torch.cat((output, context, embedded), dim=1))
        return prediction, hidden, attn_weights


class Seq2Seq(nn.Module):
    def __init__(self, encoder: Encoder, decoder: Decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def create_mask(self, src):
        return (src != PAD_IDX)

    def forward(self, src, src_lengths, tgt=None, max_len=30, teacher_forcing_ratio=0.5):
        """
        If `tgt` is provided, runs in training mode with teacher forcing.
        If `tgt` is None, runs in pure inference (greedy decoding) mode for `max_len` steps.
        """
        batch_size = src.shape[0]
        encoder_outputs, hidden = self.encoder(src, src_lengths)
        mask = self.create_mask(src)

        vocab_size = self.decoder.fc_out.out_features
        target_len = tgt.shape[1] if tgt is not None else max_len

        outputs = torch.zeros(batch_size, target_len, vocab_size).to(self.device)
        input_token = torch.full((batch_size,), SOS_IDX, dtype=torch.long, device=self.device)

        for t in range(target_len):
            output, hidden, _ = self.decoder(input_token, hidden, encoder_outputs, mask)
            outputs[:, t, :] = output
            top1 = output.argmax(1)

            if tgt is not None and random.random() < teacher_forcing_ratio:
                input_token = tgt[:, t]
            else:
                input_token = top1

        return outputs

    @torch.no_grad()
    def generate(self, src, src_lengths, max_len=30):
        """Greedy decoding for inference. Returns a list of token id lists (one per batch item)."""
        self.eval()
        batch_size = src.shape[0]
        encoder_outputs, hidden = self.encoder(src, src_lengths)
        mask = self.create_mask(src)

        input_token = torch.full((batch_size,), SOS_IDX, dtype=torch.long, device=self.device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        results = [[] for _ in range(batch_size)]

        for _ in range(max_len):
            output, hidden, _ = self.decoder(input_token, hidden, encoder_outputs, mask)
            top1 = output.argmax(1)
            for i in range(batch_size):
                if not finished[i]:
                    results[i].append(top1[i].item())
                    if top1[i].item() == EOS_IDX:
                        finished[i] = True
            input_token = top1
            if finished.all():
                break

        return results
