#!/usr/bin/env python3
"""
llm.py -- the language-model core that the CPU and the GPU trainers share (one definition, no copies).

  A  data      token files -> batches        read_shard_list, TokenStream, SeqSampler, split_ids, val_ids
  E  schedule  the learning rate of a step    lr_at
  B  model     GPT-2-style transformer        Block, GPT       (C: the loss is GPT.forward; the summed loss is GPT.loss_sum)

The letters are the blocks of the walk-through of the training code. Block D (the update step: backward, accumulation, clipping, AdamW) and block F
(evaluation) live in the two trainers because they depend on the device.
Every definition below was moved UNCHANGED from proxy_data.py and train_proxy.py (the move was checked against the original scripts, see the README), except the last three functions: make_optimizer,
count_flops_per_token and topic_validation were written out twice, in the CPU and in the GPU trainer, and are now written once (the trainers call them).

The property that the whole scaling study rests on: the order of the training sequences depends only on (seed, number of sequences, batch size, step),
never on the number of processes, so 1, 2, 4, 8 or 16 processes (or GPUs) see exactly the same global batch at every step; process r of N takes the r-th slice.
"""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------------------------------------
# A. data: token files -> batches
# ----------------------------------------------------------------------------------------------------------


def read_shard_list(tokens_dir, n_shards, list_file=None):
    """Training shards. With list_file: ALL shards named in that file (one name per line; relative to tokens_dir
    unless absolute), e.g. proxy_cpu_shards.txt written by make_proxy_sets.py. Without it: the first n_shards
    listed in train_shards.txt (written by `prep_data.py make-val`)."""
    if list_file:
        path = list_file if os.path.isabs(list_file) else os.path.join(tokens_dir, list_file)
        with open(path) as f:
            return [os.path.join(tokens_dir, line.strip()) for line in f if line.strip()]
    with open(os.path.join(tokens_dir, "train_shards.txt")) as f:
        names = [line.strip() for line in f if line.strip()]
    if n_shards > len(names):
        raise ValueError(f"asked for {n_shards} shards, only {len(names)} listed")
    return [os.path.join(tokens_dir, n) for n in names[:n_shards]]


class TokenStream:
    """Several uint16 shard files viewed as one long, memory-mapped token stream."""

    def __init__(self, paths):
        self.maps = [np.memmap(p, dtype=np.uint16, mode="r") for p in paths]
        self.sizes = np.array([len(m) for m in self.maps], dtype=np.int64)
        self.cum = np.concatenate([[0], np.cumsum(self.sizes)])
        self.total = int(self.cum[-1])

    def read(self, start, n):
        """tokens [start, start+n) of the concatenated stream, as int64."""
        if start < 0 or n < 0 or start + n > self.total:
            raise IndexError(f"read({start}, {n}) outside the stream of {self.total} tokens")
        out = np.empty(n, dtype=np.int64)
        pos = 0
        while pos < n:
            g = start + pos
            i = int(np.searchsorted(self.cum, g, side="right") - 1)
            off = g - int(self.cum[i])
            take = min(n - pos, int(self.sizes[i]) - off)
            out[pos:pos + take] = self.maps[i][off:off + take]
            pos += take
        return out


class SeqSampler:
    """Sequences are consecutive windows of ctx+1 tokens (inputs = window[:-1], targets = window[1:]).
    By default one pass over all the data: step * batch must not exceed the number of sequences.
    unique=N uses only a random subset of N sequences and goes over it again and again (epoch e has its own shuffle), so that the
    number of training steps stays the same while the amount of DIFFERENT data shrinks: N = 100% / 50% / 25% of step * batch
    means every sequence is seen 1 / 2 / 4 times."""

    def __init__(self, stream, ctx, seed, unique=None):
        self.stream, self.ctx, self.seed = stream, ctx, seed
        n_total = (stream.total - 1) // ctx
        base = np.random.default_rng(seed).permutation(n_total)
        if unique is not None and unique > n_total:
            raise ValueError(f"unique={unique} sequences requested, only {n_total} available")
        self.perm = base if unique is None else base[:unique]           # epoch 0: a random order of the (subset of) sequences
        self.n_seq, self.repeat, self._orders = len(self.perm), unique is not None, {}

    def _order(self, epoch):
        if epoch == 0:
            return None
        if epoch not in self._orders:
            self._orders[epoch] = np.random.default_rng((self.seed, int(epoch))).permutation(self.n_seq)
        return self._orders[epoch]

    def batch_indices(self, step, batch):
        """Indices of the sequences of one training step. They depend only on the seed and the step, so every number of processes sees the same data; with repeat on, the data is used again in a new order after each pass."""
        a = step * batch
        b = a + batch
        if not self.repeat:
            if b > self.n_seq:
                raise ValueError(f"step {step} needs sequences up to {b}, only {self.n_seq} available: use more shards")
            return self.perm[a:b]
        g = np.arange(a, b)
        epoch, pos = g // self.n_seq, g % self.n_seq
        out = np.empty(batch, dtype=np.int64)
        for e in np.unique(epoch):
            m = epoch == e
            order = self._order(int(e))
            out[m] = self.perm[pos[m] if order is None else order[pos[m]]]
        return out

    def get(self, seq_ids):
        w = np.stack([self.stream.read(int(s) * self.ctx, self.ctx + 1) for s in seq_ids])
        return w[:, :-1], w[:, 1:]


def split_ids(ids, rank, nproc):
    """The rank-th equal slice of a global batch."""
    if len(ids) % nproc:
        raise ValueError(f"batch of {len(ids)} sequences is not divisible by {nproc} processes")
    per = len(ids) // nproc
    return ids[rank * per:(rank + 1) * per]


def val_ids(stream, ctx, n_tokens, nproc):
    """The first n_tokens // ctx validation sequences, trimmed so that they divide evenly among processes."""
    n_avail = (stream.total - 1) // ctx
    n = min(n_tokens // ctx, n_avail)
    n -= n % nproc
    if n <= 0:
        raise ValueError("validation set too small for this many processes")
    return np.arange(n)


# ----------------------------------------------------------------------------------------------------------
# E. the learning-rate schedule
# ----------------------------------------------------------------------------------------------------------


def lr_at(step, total, peak, warmup, schedule="cosine", min_ratio=0.1, cooldown_frac=0.2):
    """Learning rate at a given step (0-based).
    cosine: linear warm-up, then cosine decay to min_ratio * peak.
    constant_cooldown: linear warm-up, constant, then a linear cooldown to min_ratio * peak over the last
    cooldown_frac of the steps."""
    if warmup > 0 and step < warmup:
        return peak * (step + 1) / warmup
    if schedule == "cosine":
        prog = (step - warmup) / max(1, total - warmup)
        return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog)))
    if schedule == "constant_cooldown":
        start = int(total * (1 - cooldown_frac))
        if step < start:
            return peak
        prog = (step - start) / max(1, total - start)
        return peak * (1 - (1 - min_ratio) * prog)
    raise ValueError(f"unknown schedule {schedule}")


# ----------------------------------------------------------------------------------------------------------
# B. the model (C: the loss)
# ----------------------------------------------------------------------------------------------------------


class Block(nn.Module):
    """A transformer block (LayerNorm before each part): causal multi-head self-attention and a feed-forward layer of 4 times the width, each added
    to its input."""
    def __init__(self, d, n_head):
        super().__init__()
        self.n_head = n_head
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.attn_out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d)
        self.fc_out = nn.Linear(4 * d, d)

    def forward(self, x):
        """One transformer block: causal self-attention, then the feed-forward part, each added to its input (residual connection)."""
        B, T, C = x.shape
        hd = C // self.n_head
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q = q.view(B, T, self.n_head, hd).transpose(1, 2)
        k = k.view(B, T, self.n_head, hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.attn_out(y)
        x = x + self.fc_out(F.gelu(self.fc(self.ln2(x)), approximate="tanh"))
        return x


class GPT(nn.Module):
    """GPT-2 style language model: token and position embeddings, n_layer blocks, a final LayerNorm and an output layer that shares its weights
    with the token embedding."""
    def __init__(self, vocab, ctx, d, n_layer, n_head):
        """Build the layers and initialise them like GPT-2: weights normal(0, 0.02), and the projections that feed the residual stream scaled down
        by 1 / sqrt(2 x n_layer)."""
        super().__init__()
        assert d % n_head == 0
        self.ctx = ctx
        self.wte = nn.Embedding(vocab, d)
        self.wpe = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d)
        self.apply(self._init)
        for name, p in self.named_parameters():          # GPT-2 style scaling of the residual projections
            if name.endswith("attn_out.weight") or name.endswith("fc_out.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(m):
        """Normal(0, 0.02) weights and zero biases."""
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def logits(self, idx):
        """The score of every token of the vocabulary at every position of idx: shape (batch, T, vocab)."""
        T = idx.shape[1]
        x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return F.linear(self.ln_f(x), self.wte.weight)    # output layer tied to the input embedding

    def forward(self, idx, targets):
        """The training loss: the mean cross-entropy of the next-token predictions."""
        lg = self.logits(idx)
        return F.cross_entropy(lg.view(-1, lg.size(-1)), targets.reshape(-1))

    def loss_sum(self, idx, targets):
        """The cross-entropy summed over all tokens (for the validation loss, which is averaged afterwards over all tokens and processes)."""
        lg = self.logits(idx)
        return F.cross_entropy(lg.view(-1, lg.size(-1)), targets.reshape(-1), reduction="sum")


# ----------------------------------------------------------------------------------------------------------
# shared by the two trainers (written once in the clean-up; each trainer had a copy)
# ----------------------------------------------------------------------------------------------------------


def make_optimizer(model, lr, wd, fused):
    """AdamW (betas 0.9, 0.95): weight decay `wd` on the matrices (dim >= 2: the weights and the embeddings), none on biases and LayerNorm."""
    decay = [q for q in model.parameters() if q.dim() >= 2]
    no_decay = [q for q in model.parameters() if q.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95),
                             fused=True if fused else None)


def count_flops_per_token(model, layers, d_model, ctx):
    """Training FLOPs per token, forward + backward (the convention of the MFU, PaLM): 6 x the matrix parameters (the tied output matrix once, the position table
    not) + 12 x layers x width x context for the attention scores."""
    n_matmul = sum(q.numel() for nm, q in model.named_parameters() if q.dim() == 2 and not nm.startswith("wpe"))
    return 6 * n_matmul + 12 * layers * d_model * ctx


def topic_validation(tokens_dir, val_topics, ctx, world, evaluate_one):
    """The loss on every topic of the stratified validation set (python pools.py val): the same number of windows for every topic, split evenly over the `world`
    processes. evaluate_one(stream, ids) is the evaluate() of the trainer (CPU or GPU) for those windows. Returns one loss per topic."""
    base = val_topics if os.path.isabs(val_topics) else os.path.join(tokens_dir, val_topics)
    with open(base + ".json") as f:
        meta_t = json.load(f)
    if meta_t["ctx"] != ctx:
        sys.exit(f"the topic validation set was made for context {meta_t['ctx']}, this run uses {ctx}")
    topic_stream = TokenStream([base + ".bin"])
    n_win = meta_t["windows_per_topic"] - meta_t["windows_per_topic"] % world          # the windows are split evenly over the processes
    topic_loss = []
    for blk in meta_t["topics"]:
        first = blk["start"] // ctx
        topic_loss.append(evaluate_one(topic_stream, np.arange(first, first + n_win)))
    return topic_loss
