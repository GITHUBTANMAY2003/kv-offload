"""Phase 1: a tiny GPT (~4 layers) built from scratch, with multi-head causal attention.

Everything here is written out by hand so each step of attention is visible.
`generate` deliberately has no KV cache: it re-runs the whole sequence every
step. That slow version is the correctness and speed baseline for Phase 2.

Phase 2 adds an optional KVCache to the forward pass and `generate_cached`,
which prefills the prompt once and then feeds only the newest token.

Phase 3 adds PagedKVCache (fixed-size blocks in a shared pool, addressed by
sequence id) and `generate_paged`.

Phase 4 adds BlockManager (blocks spread over GPU / CPU / SSD tiers), which
plugs in exactly like PagedKVCache, and `generate_offloaded`. If the manager's
eviction policy asks for attention scores, attention reports its weights.

Shape legend used in the comments:
    B  = batch size
    T  = tokens (sequence length, <= block_size)
    C  = embedding size (n_embd)
    H  = number of heads (n_head)
    D  = head size (C // H)
    V  = vocabulary size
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


# --------------------------------------------------------------------------- #
# Tokenizer
# --------------------------------------------------------------------------- #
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


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class TinyGPTConfig:
    vocab_size: int = 65
    block_size: int = 128  # context length: max tokens the model can see
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Model pieces
# --------------------------------------------------------------------------- #
class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention, written out step by step."""

    def __init__(self, config: TinyGPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = config.n_head
        self.head_size = config.n_embd // config.n_head

        # Separate projections so Q, K and V are easy to see (and, in Phase 2, to cache).
        self.query = nn.Linear(config.n_embd, config.n_embd)
        self.key = nn.Linear(config.n_embd, config.n_embd)
        self.value = nn.Linear(config.n_embd, config.n_embd)
        self.proj = nn.Linear(config.n_embd, config.n_embd)  # mixes heads back together

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Lower-triangular mask: position t may only look at positions <= t.
        # (block_size, block_size); a buffer, so it moves with .to(device) but isn't trained.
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
        """x holds T new tokens at positions start_pos .. start_pos+T-1.

        Without a cache, x is the whole sequence (start_pos must be 0).
        With a cache, x is only the new tokens; earlier K/V come from the cache.
        A PagedKVCache or BlockManager also needs the sequence id (and batch size 1).
        """
        B, T, C = x.shape  # x: (B, T, C)
        H, D = self.n_head, self.head_size
        if cache is None and start_pos != 0:
            raise ValueError("start_pos > 0 needs a cache holding the earlier tokens' keys and values")

        # 1. Project every (new) token to a query, key and value vector.
        q = self.query(x)  # (B, T, C)
        k = self.key(x)  # (B, T, C)
        v = self.value(x)  # (B, T, C)

        # 2. Split C into H heads of size D, and move heads next to batch
        #    so each head does its own attention independently.
        q = q.view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        k = k.view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        v = v.view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)

        # 2b. KV cache (Phase 2): append this step's K and V to everything seen
        #     so far, and attend over all of it. Tk = number of keys = start_pos + T.
        #     Without a cache, Tk = T and this is exactly the Phase 1 path.
        if isinstance(cache, (PagedKVCache, BlockManager)):
            if seq_id is None:
                raise ValueError(f"a {type(cache).__name__} needs seq_id")
            k, v = cache.update(seq_id, layer_idx, k, v)  # (1, H, Tk, D) each, gathered from blocks
        elif cache is not None:
            k, v = cache.update(layer_idx, k, v)  # (B, H, Tk, D) each
        if cache is not None:
            if k.shape[2] != start_pos + T:
                raise ValueError(f"cache holds {k.shape[2] - T} tokens before this step but start_pos={start_pos}")
        Tk = k.shape[2]

        # 3. Attention scores: how much each query token matches each key token.
        #    Divide by sqrt(D) so the scores don't grow with head size and
        #    push softmax into a near one-hot (vanishing-gradient) regime.
        scores = q @ k.transpose(-2, -1)  # (B, H, T, D) @ (B, H, D, Tk) -> (B, H, T, Tk)
        scores = scores / math.sqrt(D)  # (B, H, T, Tk)

        # 4. Causal mask: a token must not see the future. Setting future
        #    scores to -inf makes their softmax weight exactly 0.
        #    Rows are the queries' absolute positions start_pos .. start_pos+T-1;
        #    columns are all keys 0 .. Tk-1. Query at position p sees keys 0..p.
        mask = self.causal_mask[start_pos : start_pos + T, :Tk]  # (T, Tk)
        scores = scores.masked_fill(~mask, float("-inf"))  # (B, H, T, Tk)

        # 5. Softmax over the key axis: each row becomes weights that sum to 1.
        weights = F.softmax(scores, dim=-1)  # (B, H, T, Tk)
        if isinstance(cache, BlockManager) and cache.wants_attention_scores:
            cache.report_attention(seq_id, layer_idx, weights)  # per-block weight, for the H2O policy
        weights = self.attn_dropout(weights)

        # 6. Weighted sum of value vectors.
        out = weights @ v  # (B, H, T, Tk) @ (B, H, Tk, D) -> (B, H, T, D)

        # 7. Glue the heads back together and project.
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, H, D) -> (B, T, C)
        out = self.resid_dropout(self.proj(out))  # (B, T, C)
        return out


class MLP(nn.Module):
    """Position-wise feed-forward network: expand 4x, GELU, project back."""

    def __init__(self, config: TinyGPTConfig):
        super().__init__()
        self.fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)  # (B, T, 4C)
        x = F.gelu(x)  # (B, T, 4C)
        x = self.proj(x)  # (B, T, C)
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
        x = x + self.attn(self.ln1(x), cache, layer_idx, start_pos, seq_id)  # (B, T, C)  tokens talk to each other
        x = x + self.mlp(self.ln2(x))  # (B, T, C)  each token thinks on its own
        return x


class TinyGPT(nn.Module):
    """Decoder-only transformer: embeddings -> N blocks -> LayerNorm -> vocab logits."""

    def __init__(self, config: TinyGPTConfig):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)  # token id -> vector
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)  # position -> vector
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
        """idx holds T tokens at positions start_pos .. start_pos+T-1.

        With a cache, pass only the new tokens and the position of the first one.
        With a PagedKVCache or BlockManager, also pass the sequence id.
        """
        B, T = idx.shape  # idx: (B, T) token ids
        if start_pos + T > self.config.block_size:
            raise ValueError(
                f"positions up to {start_pos + T} exceed block_size {self.config.block_size}: "
                "the model only has position embeddings for block_size tokens"
            )

        pos = torch.arange(start_pos, start_pos + T, device=idx.device)  # (T,)
        x = self.tok_emb(idx) + self.pos_emb(pos)  # (B, T, C) + (T, C) -> (B, T, C)
        x = self.drop(x)
        for i, block in enumerate(self.blocks):
            x = block(x, cache, i, start_pos, seq_id)  # (B, T, C)
        x = self.ln_f(x)  # (B, T, C)
        logits = self.head(x)  # (B, T, V)

        loss = None
        if targets is not None:
            # Cross-entropy wants (N, V) logits and (N,) targets.
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss


# --------------------------------------------------------------------------- #
# Generation (no cache on purpose: Phase 2 baseline)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def generate(
    model: TinyGPT,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample `max_new_tokens` tokens after `idx`, one at a time.

    Every step re-runs the full forward pass over the whole (cropped) sequence
    and throws away all keys and values afterwards. That is O(T^2) work per
    token, and exactly the waste a KV cache removes in Phase 2.

    temperature=0 means greedy decoding (argmax). Pass a seeded `generator`
    (on the same device as `idx`) for repeatable sampling.
    """
    was_training = model.training
    model.eval()
    block_size = model.config.block_size
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]  # (B, T<=block_size): model can't see more than this
        logits, _ = model(idx_cond)  # (B, T, V): recomputed from scratch every step
        logits = logits[:, -1, :]  # (B, V): only the last position predicts the next token
        if temperature == 0:
            next_id = logits.argmax(dim=-1, keepdim=True)  # (B, 1)
        else:
            logits = logits / temperature
            if top_k is not None:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]  # (B, 1)
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = F.softmax(logits, dim=-1)  # (B, V)
            next_id = torch.multinomial(probs, num_samples=1, generator=generator)  # (B, 1)
        idx = torch.cat([idx, next_id], dim=1)  # (B, T+1)
    model.train(was_training)
    return idx


# --------------------------------------------------------------------------- #
# Generation with a KV cache (Phase 2)
# --------------------------------------------------------------------------- #
def _sample_next(
    logits: torch.Tensor,
    temperature: float,
    top_k: int | None,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Pick the next token from last-position logits (B, V) -> (B, 1). Same rules as `generate`."""
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)  # (B, 1)
    logits = logits / temperature
    if top_k is not None:
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]  # (B, 1)
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = F.softmax(logits, dim=-1)  # (B, V)
    return torch.multinomial(probs, num_samples=1, generator=generator)  # (B, 1)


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

    1. Prefill: one forward pass over the whole prompt fills the cache for
       every layer and gives the logits for the first new token.
    2. Decode: each step feeds only the newest token (T = 1) at its absolute
       position; attention reads all earlier K/V from the cache.

    So each decode step does O(T) attention work instead of O(T^2).

    Unlike `generate`, this does not crop to the last block_size tokens:
    cropping would shift every token's position, invalidating the cached keys.
    If prompt + new tokens would exceed block_size, it raises ValueError.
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

    # Prefill: the whole prompt in one pass, positions 0 .. T_prompt-1.
    logits, _ = model(idx, cache=cache, start_pos=0)  # (B, T_prompt, V)
    next_id = _sample_next(logits[:, -1, :], temperature, top_k, generator)  # (B, 1)
    idx = torch.cat([idx, next_id], dim=1)  # (B, T_prompt+1)

    # Decode: feed one token at a time; the cache already holds everything before it.
    for _ in range(max_new_tokens - 1):
        pos = len(cache)  # absolute position of the newest token
        logits, _ = model(next_id, cache=cache, start_pos=pos)  # (B, 1, V)
        next_id = _sample_next(logits[:, -1, :], temperature, top_k, generator)  # (B, 1)
        idx = torch.cat([idx, next_id], dim=1)  # (B, T+1)

    model.train(was_training)
    return idx


# --------------------------------------------------------------------------- #
# Generation with a paged KV cache (Phase 3)
# --------------------------------------------------------------------------- #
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
    """Like `generate_cached`, but K/V live in fixed-size blocks of a PagedKVCache.

    Prefill the prompt in one pass, then decode one token at a time.

    cache:         an existing pool to share with other sequences. If None, a
                   pool just big enough for this sequence is created.
    seq_id:        id to register the sequence under (auto-assigned if None).
    keep_sequence: if False (default), the sequence's blocks go back to the
                   free list at the end (also if an error such as OutOfBlocks
                   interrupts generation).

    Takes a single sequence (batch size 1). Raises ValueError past block_size,
    for the same reason as generate_cached.
    """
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
        n_blocks = -(-(T_prompt + max_new_tokens) // block_size)  # ceil
        param = next(model.parameters())
        cache = PagedKVCache(model.config, n_blocks, block_size, device=idx.device, dtype=param.dtype)
    seq_id = cache.add_sequence(seq_id)

    was_training = model.training
    model.eval()
    try:
        # Prefill: whole prompt, positions 0 .. T_prompt-1.
        logits, _ = model(idx, cache=cache, start_pos=0, seq_id=seq_id)  # (1, T_prompt, V)
        next_id = _sample_next(logits[:, -1, :], temperature, top_k, generator)  # (1, 1)
        idx = torch.cat([idx, next_id], dim=1)

        # Decode: one token per step at its absolute position.
        for _ in range(max_new_tokens - 1):
            pos = cache.seq_len(seq_id)
            logits, _ = model(next_id, cache=cache, start_pos=pos, seq_id=seq_id)  # (1, 1, V)
            next_id = _sample_next(logits[:, -1, :], temperature, top_k, generator)
            idx = torch.cat([idx, next_id], dim=1)
    finally:
        if not keep_sequence:
            cache.free_sequence(seq_id)
        model.train(was_training)
    return idx


# --------------------------------------------------------------------------- #
# Generation with a three-tier offloaded KV cache (Phase 4)
# --------------------------------------------------------------------------- #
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
    """Like `generate_paged`, but K/V blocks live in a BlockManager's GPU / CPU / SSD tiers.

    The prompt is prefilled one block (manager.block_size tokens) at a time,
    so every write lands in the sequence's newest block, which is on the GPU.
    That keeps prefill working when the prompt is longer than the GPU budget.
    Then decode one token per step, as before.

    manager:       the tiers to use (e.g. BlockManager.from_config(...)); may be
                   shared by several sequences.
    keep_sequence: if False (default), the sequence's blocks are released in
                   every tier at the end, also if an error interrupts generation.
    prefetch:      True / False turns the manager's background prefetcher (Phase 5)
                   on or off for this call and restores the previous setting after;
                   None (default) keeps the manager's setting.
    """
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
        # Chunked prefill: block-aligned chunks, so each chunk fills exactly one (new, newest) block.
        bs = manager.block_size
        for s in range(0, T_prompt, bs):
            logits, _ = model(idx[:, s : s + bs], cache=manager, start_pos=s, seq_id=seq_id)  # (1, <=bs, V)
        next_id = _sample_next(logits[:, -1, :], temperature, top_k, generator)  # (1, 1)
        idx = torch.cat([idx, next_id], dim=1)

        for _ in range(max_new_tokens - 1):
            pos = manager.seq_len(seq_id)
            logits, _ = model(next_id, cache=manager, start_pos=pos, seq_id=seq_id)  # (1, 1, V)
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
