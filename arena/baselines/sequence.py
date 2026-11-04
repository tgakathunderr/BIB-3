"""Sequence predictors for categorical streams: a GRU and a small causal
transformer (nanoGPT-style). They see exactly the same symbols as every
other agent, in the same order; their own recipe is to keep the symbols
seen so far and train on random windows from them with Adam."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from arena.protocol import Action, MotorSpec, NerveSpec


@dataclass(frozen=True)
class SeqConfig:
    arch: str = "transformer"  # "transformer" or "gru"
    dim: int = 128
    layers: int = 4
    heads: int = 4
    context: int = 128
    batch: int = 32
    lr: float = 1e-3
    train_every: int = 128  # one Adam step per this many new symbols
    dropout: float = 0.2  # nanoGPT's shakespeare-char setting; small data overfits without it


Cache = List[Tuple[torch.Tensor, torch.Tensor]]


class _Block(nn.Module):
    """Pre-norm GPT block whose attention can reuse cached keys/values."""

    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.drop = nn.Dropout(dropout)
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x: torch.Tensor, past: Optional[Tuple[torch.Tensor, torch.Tensor]]):
        b, t, c = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(c, dim=2)
        q, k, v = (z.view(b, t, self.heads, c // self.heads).transpose(1, 2) for z in (q, k, v))
        mask = None
        if past is not None:
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
            if t > 1:  # new tokens see all cached ones, but not each other's future
                mask = torch.ones(t, k.shape[2], dtype=torch.bool).tril(k.shape[2] - t)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=past is None)
        x = x + self.drop(self.proj(y.transpose(1, 2).reshape(b, t, c)))
        return x + self.drop(self.mlp(self.ln2(x))), (k, v)


class _Transformer(nn.Module):
    """nanoGPT-style causal transformer with incremental (KV-cached) decoding."""

    def __init__(self, vocab: int, cfg: SeqConfig) -> None:
        super().__init__()
        self.tok = nn.Embedding(vocab, cfg.dim)
        self.pos = nn.Embedding(cfg.context, cfg.dim)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(_Block(cfg.dim, cfg.heads, cfg.dropout)
                                    for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, vocab)

    def forward(self, x: torch.Tensor, past: Optional[Cache] = None):
        start = 0 if past is None else past[0][0].shape[2]
        h = self.drop(self.tok(x) + self.pos(torch.arange(start, start + x.shape[1])))
        cache: Cache = []
        for i, block in enumerate(self.blocks):
            h, kv = block(h, None if past is None else past[i])
            cache.append(kv)
        return self.head(self.norm(h)), cache


class _GRU(nn.Module):
    def __init__(self, vocab: int, cfg: SeqConfig) -> None:
        super().__init__()
        self.tok = nn.Embedding(vocab, cfg.dim)
        self.rnn = nn.GRU(cfg.dim, cfg.dim, num_layers=2, batch_first=True,
                          dropout=cfg.dropout)
        self.drop = nn.Dropout(cfg.dropout)
        self.head = nn.Linear(cfg.dim, vocab)

    def forward(self, x: torch.Tensor, h: Optional[torch.Tensor] = None):
        out, h = self.rnn(self.drop(self.tok(x)), h)
        return self.head(self.drop(out)), h


class SequenceSocket:
    def __init__(self, nerves: NerveSpec, motor: MotorSpec, seed: int, cfg: SeqConfig) -> None:
        if nerves.kind != "categorical":
            raise ValueError("sequence baselines only plug into categorical streams")
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.cfg = cfg
        self.vocab = nerves.size
        self.net = _Transformer(self.vocab, cfg) if cfg.arch == "transformer" else _GRU(self.vocab, cfg)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr)
        self.episodes: List[np.ndarray] = []
        self.current: List[int] = []
        self.new_symbols = 0
        self.hidden: Optional[torch.Tensor] = None  # GRU state
        self.cache: Optional[Cache] = None  # transformer keys/values
        self.logits: Optional[torch.Tensor] = None
        self.seen = 0  # symbols of ``current`` already fed into hidden/cache

    def act(self, obs: np.ndarray, reward: float, learn: bool) -> Action:
        symbol = int(np.argmax(obs))
        self.current.append(symbol)
        if learn:
            self.new_symbols += 1
            if self.new_symbols % self.cfg.train_every == 0:
                self._train_step()
        return 0

    def _catch_up(self) -> None:
        """Feed symbols seen since the last prediction into the model state.
        Done lazily, so streaming without predicting costs nothing extra."""
        backlog = self.current[self.seen:]
        if not backlog:
            return
        self.net.eval()
        with torch.no_grad():
            if self.cfg.arch == "gru":
                out, self.hidden = self.net(torch.tensor([backlog]), self.hidden)
            else:
                cached = 0 if self.cache is None else self.cache[0][0].shape[2]
                if self.cache is None or cached + len(backlog) > self.cfg.context:
                    # (Re)prime from the recent past; keeps context within the window.
                    ctx = torch.tensor([self.current[-(self.cfg.context // 2):]])
                    out, self.cache = self.net(ctx)
                else:
                    out, self.cache = self.net(torch.tensor([backlog]), self.cache)
        self.logits = out[0, -1]
        self.seen = len(self.current)

    def predict(self) -> np.ndarray:
        self._catch_up()
        if self.logits is None:
            return np.full(self.vocab, 1.0 / self.vocab)
        return F.softmax(self.logits, dim=-1).numpy().astype(np.float64)

    def end(self, obs, reward: float, terminal: bool, learn: bool) -> None:
        if learn and len(self.current) > 1:
            self.episodes.append(np.asarray(self.current, np.int64))
        self.current, self.hidden, self.cache, self.logits = [], None, None, None
        self.seen = 0

    def _train_step(self) -> None:
        pool = self.episodes + ([np.asarray(self.current, np.int64)] if len(self.current) > 1 else [])
        pool = [e for e in pool if len(e) > 2]
        if not pool:
            return
        span = self.cfg.context + 1
        xs, ys = [], []
        for _ in range(self.cfg.batch):
            seq = pool[int(self.rng.integers(len(pool)))]
            length = min(span, len(seq))
            start = int(self.rng.integers(0, len(seq) - length + 1))
            window = seq[start:start + length]
            pad = span - length
            xs.append(np.pad(window[:-1], (0, pad)))
            ys.append(np.pad(window[1:], (0, pad), constant_values=-1))
        x, y = torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))
        self.net.train()
        out = self.net(x)[0]
        loss = F.cross_entropy(out.reshape(-1, self.vocab), y.reshape(-1), ignore_index=-1)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.cache = None  # weights changed; cached keys/values are stale


class SequenceAgent:
    def __init__(self, cfg: SeqConfig = SeqConfig()) -> None:
        self.cfg = cfg
        self.name = cfg.arch

    def plug(self, nerves: NerveSpec, motor: MotorSpec, seed: int) -> SequenceSocket:
        return SequenceSocket(nerves, motor, seed, self.cfg)
