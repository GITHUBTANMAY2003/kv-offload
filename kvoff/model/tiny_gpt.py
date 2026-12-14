"""A tiny GPT built from scratch, with generation without a cache and with each KV cache.
Shapes: B batch, T tokens, Tk cached + new tokens, C embedding, H heads, D head size, V vocabulary.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from kvoff.cache.naive import KVCache
from kvoff.cache.paged import PagedKVCache
from kvoff.manager import BlockManager


class CharTokenizer:
    """Character-level tokenizer: every distinct character is one token."""

    def __init__(self, chars: list[str]):
        self.chars = list(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)


@dataclass
class TinyGPTConfig:
    """Model size and dropout."""

    vocab_size: int = 65
    block_size: int = 128  # context length, not the cache's block size
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention, written out step by step."""

    def __init__(self, config: TinyGPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = config.n_head
        self.head_size = config.n_embd // config.n_head

        self.query = nn.Linear(config.n_embd, config.n_embd)
        self.key = nn.Linear(config.n_embd, config.n_embd)
        self.value = nn.Linear(config.n_embd, config.n_embd)
        self.proj = nn.Linear(config.n_embd, config.n_embd)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # A buffer, so it moves with .to(device) but isn't trained.
        mask = torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        cache: KVCache | PagedKVCache | BlockManager | None = None,
        layer_idx: int = 0,
        start_pos: int = 0,
        seq_id: int | None = None,
    ) -> torch.Tensor:
        """x holds the tokens from position start_pos on: the whole sequence, or only the new ones with a cache."""
        B, T, C = x.shape
        H, D = self.n_head, self.head_size
        if cache is None and start_pos != 0:
            raise ValueError("start_pos > 0 needs a cache holding the earlier tokens' keys and values")

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        q = q.view(B, T, H, D).transpose(1, 2)  # (B, T, C) -> (B, H, T, D)
        k = k.view(B, T, H, D).transpose(1, 2)
        v = v.view(B, T, H, D).transpose(1, 2)

        if isinstance(cache, (PagedKVCache, BlockManager)):
            if seq_id is None:
                raise ValueError(f"a {type(cache).__name__} needs seq_id")
            k, v = cache.update(seq_id, layer_idx, k, v)  # (1, H, Tk, D)
        elif cache is not None:
            k, v = cache.update(layer_idx, k, v)  # (B, H, Tk, D)
        if cache is not None:
            if k.shape[2] != start_pos + T:
                raise ValueError(f"cache holds {k.shape[2] - T} tokens before this step but start_pos={start_pos}")
        Tk = k.shape[2]

        # Dividing by sqrt(D) keeps the softmax from saturating as the head size grows.
        scores = q @ k.transpose(-2, -1)  # (B, H, T, D) @ (B, H, D, Tk) -> (B, H, T, Tk)
        scores = scores / math.sqrt(D)

        # Rows are the new tokens' absolute positions, so start at start_pos: position p sees keys 0..p.
        mask = self.causal_mask[start_pos : start_pos + T, :Tk]
        scores = scores.masked_fill(~mask, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        if isinstance(cache, BlockManager) and cache.wants_attention_scores:
            cache.report_attention(seq_id, layer_idx, weights)
        weights = self.attn_dropout(weights)

        out = weights @ v  # (B, H, T, Tk) @ (B, H, Tk, D) -> (B, H, T, D)

        out = out.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, H, D) -> (B, T, C)
        out = self.resid_dropout(self.proj(out))
        return out


class MLP(nn.Module):
    """Position-wise feed-forward network: expand 4x, GELU, project back."""

    def __init__(self, config: TinyGPTConfig):
        super().__init__()
        self.fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        x = F.gelu(x)
        x = self.proj(x)
        return self.dropout(x)


class Block(nn.Module):
    """Pre-LayerNorm transformer block: x + attn(ln(x)), then x + mlp(ln(x))."""

    def __init__(self, config: TinyGPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        cache: KVCache | PagedKVCache | BlockManager | None = None,
        layer_idx: int = 0,
        start_pos: int = 0,
        seq_id: int | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), cache, layer_idx, start_pos, seq_id)
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    """Decoder-only transformer: embeddings -> N blocks -> LayerNorm -> vocab logits."""

    def __init__(self, config: TinyGPTConfig):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        cache: KVCache | PagedKVCache | BlockManager | None = None,
        start_pos: int = 0,
        seq_id: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """idx holds the tokens from position start_pos on: the whole sequence, or only the new ones with a cache."""
        B, T = idx.shape
        if start_pos + T > self.config.block_size:
            raise ValueError(
                f"positions up to {start_pos + T} exceed block_size {self.config.block_size}: "
                "the model only has position embeddings for block_size tokens"
            )

        pos = torch.arange(start_pos, start_pos + T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        x = self.drop(x)
        for i, block in enumerate(self.blocks):
            x = block(x, cache, i, start_pos, seq_id)
        x = self.ln_f(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss


@torch.no_grad()
def generate(
    model: TinyGPT,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample tokens one at a time with no KV cache: the correctness and speed baseline."""
    was_training = model.training
    model.eval()
    block_size = model.config.block_size
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]
        if temperature == 0:
            next_id = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k is not None:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1, generator=generator)
        idx = torch.cat([idx, next_id], dim=1)
    model.train(was_training)
    return idx


def _sample_next(
    logits: torch.Tensor,
    temperature: float,
    top_k: int | None,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Pick the next token from last-position logits. Same rules as `generate`."""
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None:
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


@torch.no_grad()
def generate_cached(
    model: TinyGPT,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Like `generate`, but reuses past keys and values through a KVCache.
    Raises past block_size: cropping would shift every position and invalidate the cache.
    """
    B, T_prompt = idx.shape
    block_size = model.config.block_size
    if T_prompt + max_new_tokens > block_size:
        raise ValueError(
            f"prompt ({T_prompt}) + max_new_tokens ({max_new_tokens}) = {T_prompt + max_new_tokens} "
            f"exceeds block_size ({block_size}). The model has only {block_size} position embeddings, "
            "and generate_cached cannot crop old tokens the way generate does, because cropping "
            "shifts every position and invalidates the cached keys and values."
        )
    if max_new_tokens <= 0:
        return idx

    was_training = model.training
    model.eval()
    cache = KVCache(model.config.n_layer)

    logits, _ = model(idx, cache=cache, start_pos=0)
    next_id = _sample_next(logits[:, -1, :], temperature, top_k, generator)
    idx = torch.cat([idx, next_id], dim=1)

    for _ in range(max_new_tokens - 1):
        pos = len(cache)
        logits, _ = model(next_id, cache=cache, start_pos=pos)
        next_id = _sample_next(logits[:, -1, :], temperature, top_k, generator)
        idx = torch.cat([idx, next_id], dim=1)

    model.train(was_training)
    return idx


@torch.no_grad()
def generate_paged(
    model: TinyGPT,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
    cache: PagedKVCache | None = None,
    seq_id: int | None = None,
    keep_sequence: bool = False,
    block_size: int = 16,
) -> torch.Tensor:
    """Like `generate_cached`, but K/V live in fixed-size blocks of a PagedKVCache."""
    B, T_prompt = idx.shape
    if B != 1:
        raise ValueError(f"generate_paged takes one sequence (batch size 1), got {B}")
    max_positions = model.config.block_size
    if T_prompt + max_new_tokens > max_positions:
        raise ValueError(
            f"prompt ({T_prompt}) + max_new_tokens ({max_new_tokens}) = {T_prompt + max_new_tokens} "
            f"exceeds block_size ({max_positions}). The model has only {max_positions} position embeddings, "
            "and a cached generator cannot crop old tokens without invalidating the cached keys and values."
        )
    if max_new_tokens <= 0:
        return idx

    if cache is None:
        n_blocks = -(-(T_prompt + max_new_tokens) // block_size)
        param = next(model.parameters())
        cache = PagedKVCache(model.config, n_blocks, block_size, device=idx.device, dtype=param.dtype)
    seq_id = cache.add_sequence(seq_id)

    was_training = model.training
    model.eval()
    try:
        logits, _ = model(idx, cache=cache, start_pos=0, seq_id=seq_id)
        next_id = _sample_next(logits[:, -1, :], temperature, top_k, generator)
        idx = torch.cat([idx, next_id], dim=1)

        for _ in range(max_new_tokens - 1):
            pos = cache.seq_len(seq_id)
            logits, _ = model(next_id, cache=cache, start_pos=pos, seq_id=seq_id)
            next_id = _sample_next(logits[:, -1, :], temperature, top_k, generator)
            idx = torch.cat([idx, next_id], dim=1)
    finally:
        if not keep_sequence:
            cache.free_sequence(seq_id)
        model.train(was_training)
    return idx


@torch.no_grad()
def generate_offloaded(
    model: TinyGPT,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
    *,
    manager: BlockManager,
    seq_id: int | None = None,
    keep_sequence: bool = False,
    prefetch: bool | None = None,
) -> torch.Tensor:
    """Like `generate_paged`, but K/V blocks live in a BlockManager's GPU / CPU / SSD tiers."""
    B, T_prompt = idx.shape
    if B != 1:
        raise ValueError(f"generate_offloaded takes one sequence (batch size 1), got {B}")
    max_positions = model.config.block_size
    if T_prompt + max_new_tokens > max_positions:
        raise ValueError(
            f"prompt ({T_prompt}) + max_new_tokens ({max_new_tokens}) = {T_prompt + max_new_tokens} "
            f"exceeds block_size ({max_positions}). The model has only {max_positions} position embeddings, "
            "and a cached generator cannot crop old tokens without invalidating the cached keys and values."
        )
    if max_new_tokens <= 0:
        return idx

    restore_prefetch = None
    if prefetch is not None and prefetch != manager.prefetch:
        restore_prefetch = manager.prefetch
        manager.set_prefetch(prefetch)
    seq_id = manager.add_sequence(seq_id)
    was_training = model.training
    model.eval()
    try:
        # One block per chunk, so every write lands in the newest block, which is on the GPU.
        bs = manager.block_size
        for s in range(0, T_prompt, bs):
            logits, _ = model(idx[:, s : s + bs], cache=manager, start_pos=s, seq_id=seq_id)
        next_id = _sample_next(logits[:, -1, :], temperature, top_k, generator)
        idx = torch.cat([idx, next_id], dim=1)

        for _ in range(max_new_tokens - 1):
            pos = manager.seq_len(seq_id)
            logits, _ = model(next_id, cache=manager, start_pos=pos, seq_id=seq_id)
            next_id = _sample_next(logits[:, -1, :], temperature, top_k, generator)
            idx = torch.cat([idx, next_id], dim=1)
    finally:
        try:
            if not keep_sequence:
                manager.free_sequence(seq_id)
        finally:
            model.train(was_training)
            if restore_prefetch is not None:
                manager.set_prefetch(restore_prefetch)
    return idx
