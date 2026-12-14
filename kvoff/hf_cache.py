"""Runs a Hugging Face model (Qwen2.5-0.5B) on our BlockManager, for one sequence.
Cached keys never change, because Qwen applies rotary embeddings before caching them.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
from transformers import Cache

from kvoff.manager import BlockManager, OffloadStats


class OffloadedCache(Cache):
    """What Hugging Face sees as its cache. Holds no tensors itself: everything is in `self.manager`."""

    def __init__(self, model, gpu_blocks: int, cpu_blocks: int = 0, ssd_blocks: int = 0, **manager_options):
        """manager_options: block_size, policy, prefetch, scratch_dir (see BlockManager)."""
        super().__init__(layers=[])
        cfg = model.config
        kv_heads = cfg.num_key_value_heads
        head_size = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        # BlockManager computes head size as n_embd // n_head, so give it the K/V width, not the model width.
        shape = SimpleNamespace(n_layer=cfg.num_hidden_layers, n_head=kv_heads, n_embd=kv_heads * head_size)
        self.manager = BlockManager(shape, gpu_blocks, cpu_blocks, ssd_blocks,
                                    device=model.device, dtype=model.dtype, **manager_options)
        self.seq_id = self.manager.add_sequence()
        self._hooks = []
        if self.manager.wants_attention_scores:
            self._report_attention_from(model)

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        """Store the new tokens' K/V for one layer; return that layer's K/V for all tokens."""
        return self.manager.update(self.seq_id, layer_idx, key_states, value_states)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Tokens cached so far. Hugging Face uses it for the next token's position."""
        return self.manager.seq_len(self.seq_id)

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        """(number of keys attention will see, index of the first one): sizes the attention mask."""
        return self.get_seq_length() + query_length, 0

    @property
    def is_croppable(self) -> bool:
        """We cannot remove tokens. On MPS, generate() would otherwise run one step too many and undo it."""
        return False

    def _report_attention_from(self, model) -> None:
        """After each attention layer runs, pass its softmax weights to the policy."""
        if model.config._attn_implementation != "eager":
            self.manager.close()
            raise ValueError("the h2o policy needs attention weights, which only eager attention returns: "
                             "load the model with attn_implementation='eager'")

        def hook(attention, inputs, output):
            self.manager.report_attention(self.seq_id, attention.layer_idx, output[1])

        self._hooks = [layer.self_attn.register_forward_hook(hook) for layer in model.model.layers]

    def close(self) -> None:
        """Remove the hooks, stop the prefetch worker and delete the SSD file. `manager.stats` stays readable."""
        for h in self._hooks:
            h.remove()
        self._hooks = []
        self.manager.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def generate_greedy(model, input_ids: torch.Tensor, max_new_tokens: int, cache: OffloadedCache | None = None,
                    **generate_options) -> torch.Tensor:
    """Greedy model.generate with our cache, or with Hugging Face's default one if `cache` is None.
    Ours prefills one block at a time, so every write lands in the newest block, which is on the GPU.
    """
    if cache is not None:
        generate_options.update(cache=cache, prefill_chunk_size=cache.manager.block_size)
    return model.generate(input_ids, attention_mask=torch.ones_like(input_ids), do_sample=False,
                          max_new_tokens=max_new_tokens, pad_token_id=model.config.eos_token_id, **generate_options)


def generate_hf_offloaded(model, input_ids: torch.Tensor, max_new_tokens: int, gpu_blocks: int,
                          cpu_blocks: int = 0, ssd_blocks: int = 0, policy: str = "lru", prefetch: bool = False,
                          block_size: int = 16, scratch_dir="scratch/kv_ssd") -> tuple[torch.Tensor, OffloadStats]:
    """Greedy generation with the KV cache spread over GPU / CPU / SSD. Returns (prompt + new tokens, stats)."""
    with OffloadedCache(model, gpu_blocks, cpu_blocks, ssd_blocks, policy=policy, prefetch=prefetch,
                        block_size=block_size, scratch_dir=scratch_dir) as cache:
        return generate_greedy(model, input_ids, max_new_tokens, cache), cache.manager.stats
