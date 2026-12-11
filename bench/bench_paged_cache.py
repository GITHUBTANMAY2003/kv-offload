"""Phase 3 benchmark: naive KV cache vs paged KV cache.

Loads checkpoints/tiny_gpt.pt and, on CPU and (if available) MPS:

1. Single sequence, total lengths 32, 64, 128 (greedy):
   ms/token for generate_cached (naive) and generate_paged (paged, 16-token
   blocks), whether outputs match the uncached baseline, and KV memory
   reserved / used / wasted.
2. Several sequences of different lengths sharing one pool, decoded
   round-robin: blocks used, memory, and whether each output matches
   generating it alone.

Memory columns (KiB of K and V, all layers):
  pool       whole paged pool reserved up front (free blocks included)
  allocated  memory handed to sequences (for paged: blocks owned by sequences)
  used       memory holding real tokens
  wasted     allocated - used (empty slots in partly filled last blocks)
For comparison, "contiguous" is what a non-paged allocator would reserve:
a max-length (block_size = 128 tokens) buffer per sequence, up front.

Outputs: results/phase3_paged.csv, results/phase3_memory.png

    python bench/bench_paged_cache.py
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from kvoff.cache.naive import KVCache  # noqa: E402
from kvoff.cache.paged import PagedKVCache  # noqa: E402
from kvoff.model.tiny_gpt import (  # noqa: E402
    CharTokenizer,
    TinyGPT,
    TinyGPTConfig,
    generate,
    generate_cached,
    generate_paged,
)

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints" / "tiny_gpt.pt"
RESULTS = ROOT / "results"
PROMPT = "ROMEO:\n"
BLOCK = 16
MULTI_PROMPTS = ["ROMEO:\n", "JULIET:\nO Romeo, ", "First Citizen:\nBefore we proceed any further, ",
                 "KING RICHARD II:\n"]
MULTI_TOTALS = [40, 128, 75, 100]

# Chart colors: validated categorical slots 1 and 2 (blue, orange), text inks.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def time_call(fn, device) -> float:
    sync(device)
    t0 = time.perf_counter()
    fn()
    sync(device)
    return time.perf_counter() - t0


def load_model(device):
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=True)
    model = TinyGPT(TinyGPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), CharTokenizer(ckpt["chars"])


@torch.no_grad()
def naive_cache_bytes(model, prompt, new) -> int:
    """Bytes the naive cache holds at the end of generate_cached (prompt + new - 1 tokens)."""
    cache = KVCache(model.config.n_layer)
    T = prompt.shape[1] + new - 1
    model(torch.zeros((1, T), dtype=torch.long, device=prompt.device), cache=cache, start_pos=0)
    return cache.nbytes()


def single_sequence(model, tok, device, lengths, warmup, repeats):
    rows = []
    prompt = torch.tensor([tok.encode(PROMPT)], device=device)
    P = prompt.shape[1]
    per_token = 2 * model.config.n_layer * model.config.n_embd * 4
    for L in lengths:
        new = L - P
        n_blocks = -(-L // BLOCK)
        pool = PagedKVCache(model.config, n_blocks, BLOCK, device=device)
        run_naive = lambda: generate_cached(model, prompt, new, temperature=0)  # noqa: E731
        run_paged = lambda: generate_paged(model, prompt, new, temperature=0, cache=pool)  # noqa: E731

        base = generate(model, prompt, new, temperature=0).cpu()
        match_naive = torch.equal(run_naive().cpu(), base)
        match_paged = torch.equal(run_paged().cpu(), base)
        for _ in range(warmup):
            run_naive(), run_paged()
        t_naive = statistics.median(time_call(run_naive, device) for _ in range(repeats))
        t_paged = statistics.median(time_call(run_paged, device) for _ in range(repeats))

        # Memory at the end of generation: keep the sequence once to read the pool's accounting.
        generate_paged(model, prompt, new, temperature=0, cache=pool, seq_id=0, keep_sequence=True)
        paged_used, paged_alloc = pool.used_bytes(), pool.allocated_bytes()
        paged_wasted, blocks_used = pool.wasted_bytes(), pool.num_used_blocks()
        pool.free_sequence(0)
        naive_bytes = naive_cache_bytes(model, prompt, new)
        tokens = P + new - 1
        common = dict(device=device.type, case="single", total_len=L, sequences=1, cached_tokens=tokens)
        rows.append(dict(common, cache="naive", ms_per_token=1000 * t_naive / new, outputs_match=match_naive,
                         pool_kib=None, allocated_kib=naive_bytes / 1024, used_kib=naive_bytes / 1024, wasted_kib=0.0,
                         blocks_used=None))
        rows.append(dict(common, cache="paged", ms_per_token=1000 * t_paged / new, outputs_match=match_paged,
                         pool_kib=pool.reserved_bytes() / 1024, allocated_kib=paged_alloc / 1024,
                         used_kib=paged_used / 1024,
                         wasted_kib=paged_wasted / 1024, blocks_used=blocks_used))
        rows.append(dict(common, cache="contiguous-128", ms_per_token=None, outputs_match=None,
                         pool_kib=None, allocated_kib=128 * per_token / 1024, used_kib=tokens * per_token / 1024,
                         wasted_kib=(128 - tokens) * per_token / 1024, blocks_used=None))
        print(f"  {device.type:4s} L={L:3d}  naive {1000 * t_naive / new:6.3f} ms/tok  "
              f"paged {1000 * t_paged / new:6.3f} ms/tok  ({t_paged / t_naive:4.2f}x naive)  "
              f"match naive={match_naive} paged={match_paged}")
    return rows


@torch.no_grad()
def multi_sequence(model, tok, device):
    """Several sequences of different lengths share one pool, decoded round-robin."""
    prompts = [torch.tensor([tok.encode(p)], device=device) for p in MULTI_PROMPTS]
    news = [t - p.shape[1] for t, p in zip(MULTI_TOTALS, prompts)]
    expected = [generate(model, p, n, temperature=0).cpu() for p, n in zip(prompts, news)]
    per_token = 2 * model.config.n_layer * model.config.n_embd * 4

    pool = PagedKVCache(model.config, num_blocks=32, block_size=BLOCK, device=device)  # room for 512 tokens
    ids = [pool.add_sequence() for _ in prompts]
    outs, last, remaining = [], [], [n - 1 for n in news]
    sync(device)
    t0 = time.perf_counter()
    for sid, p in zip(ids, prompts):
        logits, _ = model(p, cache=pool, start_pos=0, seq_id=sid)
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        outs.append(torch.cat([p, nxt], 1))
        last.append(nxt)
    while any(remaining):
        for i, sid in enumerate(ids):
            if remaining[i]:
                logits, _ = model(last[i], cache=pool, start_pos=pool.seq_len(sid), seq_id=sid)
                last[i] = logits[:, -1].argmax(-1, keepdim=True)
                outs[i] = torch.cat([outs[i], last[i]], 1)
                remaining[i] -= 1
    sync(device)
    elapsed = time.perf_counter() - t0
    match = all(torch.equal(o.cpu(), e) for o, e in zip(outs, expected))
    tokens = sum(pool.seq_len(s) for s in ids)
    n = len(prompts)
    common = dict(device=device.type, case="multi", total_len=None, sequences=n, cached_tokens=tokens)
    rows = [
        dict(common, cache="paged", ms_per_token=1000 * elapsed / sum(news), outputs_match=match,
             pool_kib=pool.reserved_bytes() / 1024, allocated_kib=pool.allocated_bytes() / 1024, used_kib=pool.used_bytes() / 1024,
             wasted_kib=pool.wasted_bytes() / 1024, blocks_used=pool.num_used_blocks()),
        dict(common, cache="contiguous-128", ms_per_token=None, outputs_match=None,
             pool_kib=None, allocated_kib=n * 128 * per_token / 1024, used_kib=tokens * per_token / 1024,
             wasted_kib=(n * 128 - tokens) * per_token / 1024, blocks_used=None),
    ]
    print(f"  {device.type:4s} multi: {n} sequences (totals {MULTI_TOTALS}), {tokens} cached tokens, "
          f"{pool.num_used_blocks()}/{pool.num_blocks} blocks used, wasted "
          f"{pool.wasted_bytes() / 1024:.0f} KiB, match={match}")
    return rows


def plot_memory(df: pd.DataFrame, path: Path) -> None:
    """Stacked used + wasted KiB, contiguous vs paged, per case (CPU rows; memory is device-independent)."""
    d = df[(df["device"] == "cpu") & df["cache"].isin(["paged", "contiguous-128"])].copy()
    d["label"] = d.apply(lambda r: f"length {int(r.total_len)}" if r.case == "single"
                         else f"{int(r.sequences)} sequences\nshared pool", axis=1)
    groups = list(dict.fromkeys(d["label"]))
    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=150)
    width = 0.36
    for j, (cache, name) in enumerate([("contiguous-128", "contiguous\n(reserve 128)"), ("paged", "paged\n(16-token blocks)")]):
        sub = d[d["cache"] == cache].set_index("label").loc[groups]
        xs = [i + (j - 0.5) * (width + 0.04) for i in range(len(groups))]
        ax.bar(xs, sub["used_kib"], width, color=BLUE, label="used" if j == 0 else None)
        ax.bar(xs, sub["wasted_kib"], width, bottom=sub["used_kib"] + 2, color=ORANGE,
               label="wasted" if j == 0 else None)
        for x, u, w in zip(xs, sub["used_kib"], sub["wasted_kib"]):
            pct = 100 * w / (u + w)
            ax.text(x, u + w + 8, f"{pct:.0f}%\nwasted", ha="center", va="bottom", fontsize=7, color=TEXT)
            ax.text(x, -14, name.split("\n")[0], ha="center", va="top", fontsize=7, color=TEXT2)
    ax.set_xticks(range(len(groups)), groups)
    ax.tick_params(axis="x", pad=16)
    ax.set_ylabel("KV cache memory (KiB)", color=TEXT)
    ax.set_title("KV memory: used vs wasted, contiguous max-length buffer vs paged blocks",
                 color=TEXT, loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.12)
    ax.legend(frameon=False, labelcolor=TEXT, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lengths", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if not CKPT.exists():
        raise SystemExit(f"{CKPT.relative_to(ROOT)} not found: run scripts/train_tiny.py first")

    devices = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    rows = []
    for dev in devices:
        print(f"Benchmarking on {dev.type} (warmup={args.warmup}, repeats={args.repeats})")
        model, tok = load_model(dev)
        rows += single_sequence(model, tok, dev, args.lengths, args.warmup, args.repeats)
        rows += multi_sequence(model, tok, dev)

    RESULTS.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "phase3_paged.csv", index=False, float_format="%.4f")
    plot_memory(df, RESULTS / "phase3_memory.png")
    pd.set_option("display.width", 200)
    print("\n" + df.to_string(index=False, float_format=lambda x: f"{x:.3f}", na_rep="-"))
    measured = df["outputs_match"].dropna()
    print(f"\nAll outputs match the uncached baseline: {bool(measured.all())}")
    print("Wrote results/phase3_paged.csv, results/phase3_memory.png")


if __name__ == "__main__":
    main()
