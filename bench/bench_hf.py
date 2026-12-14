"""Phase 6 benchmark: Qwen2.5-0.5B with Hugging Face's default cache vs our BlockManager.

Best available device (CUDA, then MPS, then CPU; fp16 except on CPU), batch size 1,
greedy, 64 new tokens after a long prompt made by repeating a paragraph. Configurations:

* hf_default   Hugging Face's own cache (one-pass prefill)
* all_gpu      our manager, every block on the GPU
* offload      our manager, GPU budget = 25% / 50% of the blocks the sequence needs.
               RAM spill: the rest in RAM. SSD spill: 1 block in RAM, the rest on SSD.
               LRU, prefetch off and on.
* H2O          one offload row at 50% (RAM spill, prefetch off). It needs eager attention,
               so it has its own hf_default row, also with eager attention.

Timings cover decoding only: the clock starts, and the manager's counters are reset, when
the first new token is out. prefill_s is everything before that. With --rounds N the whole
list of configurations is run N times and the timings are medians.

  ms_per_token          decode time / (new tokens - 1); _min and _max over the rounds
  extra_ms_per_token    ms_per_token minus the all_gpu row: the full cost of offloading
  stall_ms_per_token    the part the manager measured itself waiting for blocks
  gpu_hit_rate          share of (block, layer) reads that found the block on the GPU
  moved_mb_per_token    block moves + bypass reads + prefetched slices that were used
  matches_default       tokens identical to hf_default with the same attention implementation

Outputs: results/phase6_hf.csv, results/phase6_hf.png. Rows from other devices are kept.

    python bench/bench_hf.py [--prompt-lengths 1024 2048] [--block-size 64] [--rounds 1]

For slow disks and short sessions (Colab), both off by default:

  --time-limit S   stop one of our configurations after S seconds and keep what was measured so far.
                   The `stopped` column says where. No ms_per_token if it stopped before the second new token.
  --append         keep this device's rows for other prompt lengths, so each length can be its own run

With --redraw, nothing is run: the chart is redrawn from the CSV in --results-dir.
"""

from __future__ import annotations

import argparse
import math
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.generation.streamers import BaseStreamer  # noqa: E402

from kvoff.hf_cache import OffloadedCache, generate_greedy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODEL = "Qwen/Qwen2.5-0.5B"
TEXT = ("The harbour town woke slowly. Fishermen carried their nets to the boats, the baker opened his shutters, and "
        "a thin fog moved over the water. By noon the market was full of people arguing about the price of salt. ")
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9aa0a6"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def best_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


class TimeLimitReached(Exception):
    pass


class FirstTokenTimer(BaseStreamer):
    """generate() calls put() with the prompt, then with each new token. Keeps them, and
    notes when the first new one arrives."""

    def __init__(self, cache):
        self.cache, self.tokens, self.first = cache, [], None

    def put(self, value):
        self.tokens.append(value.view(-1))
        if len(self.tokens) == 2:
            if self.cache is not None:
                self.cache.manager.reset_stats()
            self.first = time.perf_counter()

    def end(self):
        pass


def configs(n_blocks):
    """(name, attention, policy, spill, budget %, gpu, cpu, ssd, prefetch). gpu = 0 means Hugging Face's cache."""
    yield "hf_default", "sdpa", "-", "none", 100, 0, 0, 0, False
    yield "all_gpu", "sdpa", "lru", "none", 100, n_blocks, 0, 0, False
    for pct in (25, 50):
        gpu = max(2, round(n_blocks * pct / 100))
        rest = n_blocks - gpu
        for spill, cpu, ssd in (("ram", rest, 0), ("ssd", 1, rest - 1)):
            for prefetch in (False, True):
                yield "offload", "sdpa", "lru", spill, pct, gpu, cpu, ssd, prefetch
    gpu = max(2, round(n_blocks * 0.5))
    yield "hf_default", "eager", "-", "none", 100, 0, 0, 0, False
    yield "offload", "eager", "h2o", "ram", 50, gpu, n_blocks - gpu, 0, False


def run_once(model, prompt, new, block_size, cfg, time_limit=None):
    """One generation. Returns (tokens, measurements). Only our configurations have a time limit."""
    _, _, policy, _, _, gpu, cpu, ssd, prefetch = cfg
    cache = None
    if gpu:
        cache = OffloadedCache(model, gpu, cpu, ssd, policy=policy, prefetch=prefetch, block_size=block_size,
                               scratch_dir=ROOT / "scratch" / "kv_ssd")
    timer, stopped, hook = FirstTokenTimer(cache), "", None
    try:
        sync(model.device)
        t0 = time.perf_counter()
        if cache is not None and time_limit is not None:
            def check_time(*_):  # runs before every forward pass: each prefill chunk and each new token
                if time.perf_counter() - t0 > time_limit:
                    raise TimeLimitReached

            hook = model.register_forward_pre_hook(check_time)
        try:
            out = generate_greedy(model, prompt, new, cache, min_new_tokens=new, streamer=timer)
        except TimeLimitReached:
            out = torch.cat(timer.tokens)[None]  # the prompt and the new tokens so far
            done = out.shape[1] - prompt.shape[1]
            stopped = f"after {done} new tokens" if done else f"in prefill, at token {cache.get_seq_length()}"
        sync(model.device)
        t1 = time.perf_counter()
        steps = out.shape[1] - prompt.shape[1] - 1  # the first new token comes out of the prefill
        if steps < 1:  # stopped before any decode step: nothing to report per token
            return out.cpu(), dict(ms_per_token=math.nan, prefill_s=math.nan, stall_ms_per_token=math.nan,
                                   stopped=stopped, ssd_cache_bypass=cache.manager.ssd.cache_bypass if ssd else "-")
        m = dict(ms_per_token=1000 * (t1 - timer.first) / steps, prefill_s=timer.first - t0, stall_ms_per_token=0.0)
        if time_limit is not None:
            m["stopped"] = stopped
        if cache is not None:
            mgr, s = cache.manager, cache.manager.stats
            slices = s.prefetch_hits + s.prefetch_late  # one layer of one block each
            moved = sum(s.moved_bytes.values()) + s.bypass_bytes + slices * mgr.bytes_per_block // mgr.n_layer
            m.update(stall_ms_per_token=1000 * s.total_stall_s / steps, gpu_hit_rate=s.hit_rate,
                     moved_mb_per_token=moved / steps / 1e6, fallbacks=s.fallbacks,
                     gpu_cache_mb=(mgr.reserved_bytes()["gpu"] + mgr.staging_bytes) / 1e6,
                     ssd_cache_bypass=mgr.ssd.cache_bypass if ssd else "-")
        return out.cpu(), m
    finally:
        if hook is not None:
            hook.remove()
        if cache is not None:
            cache.close()


def bench(model, tok, lengths, new, block_size, rounds, time_limit=None):
    device = model.device
    ids = tok(TEXT * (max(lengths) // 30 + 1), return_tensors="pt").input_ids.to(device)
    assert ids.shape[1] >= max(lengths), "repeated text is too short"
    for attn in ("sdpa", "eager"):  # warm up the kernels
        model.set_attn_implementation(attn)
        generate_greedy(model, ids[:, :128], 4)

    samples, references, matches = {}, {}, {}
    for r in range(rounds):
        for length in lengths:
            n_blocks = -(-(length + new - 1) // block_size)  # the last new token is never cached
            for cfg in configs(n_blocks):
                name, attn = cfg[:2]
                model.set_attn_implementation(attn)
                out, m = run_once(model, ids[:, :length], new, block_size, cfg, time_limit)
                if name == "hf_default":
                    references.setdefault((length, attn), out)
                key = (length, n_blocks, cfg)
                samples.setdefault(key, []).append(m)
                if out.shape[1] > length:  # a stopped run is compared on the tokens it got to
                    expected = references[(length, attn)][:, : out.shape[1]]
                    matches[key] = matches.get(key, True) and torch.equal(out, expected)
                print(f"  round {r + 1} T={length} {name} {attn} {cfg[3]} {cfg[4]}% prefetch={cfg[8]}: "
                      f"{m['ms_per_token']:.1f} ms/token, stall {m['stall_ms_per_token']:.1f}, "
                      f"prefill {m['prefill_s']:.1f} s, match {matches.get(key, '-')}"
                      + (f", STOPPED {m['stopped']}" if m.get("stopped") else ""), flush=True)

    rows = []
    for (length, n_blocks, cfg), ms in samples.items():
        name, attn, policy, spill, pct, gpu, cpu, ssd, prefetch = cfg
        row = dict(device=device.type, dtype=str(model.dtype).removeprefix("torch."), prompt_tokens=length,
                   new_tokens=new, block_size=block_size, config=name, attention=attn, policy=policy, spill=spill,
                   gpu_budget_pct=pct, needed_blocks=n_blocks, gpu_blocks=gpu, cpu_blocks=cpu, ssd_blocks=ssd,
                   prefetch=prefetch)
        row |= ms[-1]  # counters are the same in every round; timings become medians
        for k in ("ms_per_token", "prefill_s", "stall_ms_per_token"):
            row[k] = statistics.median(m[k] for m in ms)
        row["ms_per_token_min"] = min(m["ms_per_token"] for m in ms)
        row["ms_per_token_max"] = max(m["ms_per_token"] for m in ms)
        row["matches_default"] = matches.get((length, n_blocks, cfg))  # None: no new token to compare
        rows.append(row)
    for row in rows:
        if row["config"] != "hf_default":
            floor = next(x for x in rows if x["prompt_tokens"] == row["prompt_tokens"] and x["config"] == "all_gpu")
            row["extra_ms_per_token"] = row["ms_per_token"] - floor["ms_per_token"]
    return pd.DataFrame(rows)


def label(r):
    if r.config == "hf_default":
        return f"HF default cache ({r.attention})"
    if r.config == "all_gpu":
        return "Ours, all on GPU"
    name = f"{r.policy.upper()}, GPU {r.gpu_budget_pct}%, {r.spill.upper()} spill"
    return name + (", prefetch" if r.prefetch else "") + (" (eager)" if r.attention == "eager" else "")


def plot(df, path):
    panels = list(df.groupby(["device", "prompt_tokens"], sort=False))
    fig, axes = plt.subplots(1, len(panels), figsize=(7.2 * len(panels), 5.6), squeeze=False)
    for ax, ((device, length), d) in zip(axes[0], panels):
        y = range(len(d))
        colors = [GRAY if r.config != "offload" else ORANGE if r.prefetch else BLUE for r in d.itertuples()]
        ax.barh(y, d.ms_per_token, height=0.62, color=colors)
        for yi, v in zip(y, d.ms_per_token):
            ax.text((0 if math.isnan(v) else v) + d.ms_per_token.max() * 0.01, yi,
                    "stopped by the time limit" if math.isnan(v) else f"{v:.0f}",
                    va="center", color=INK, fontsize=9)
        ax.set_yticks(y, [label(r) for r in d.itertuples()], color=INK, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, d.ms_per_token.max() * 1.12)
        ax.set_title(f"{device.upper()}, {length}-token prompt", loc="left", color=INK, fontsize=11)
        ax.set_xlabel("ms per token (decode, lower is better)", color=INK2, fontsize=9)
        ax.tick_params(axis="x", colors=INK2, labelsize=9)
        ax.tick_params(axis="y", length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GRAY, BLUE, ORANGE)]
    fig.suptitle("Qwen2.5-0.5B: decode time per token by cache configuration", x=0.01, ha="left", color=INK)
    fig.legend(handles, ["no offloading", "offloading, prefetch off", "offloading, prefetch on"], ncol=3,
               frameon=False, fontsize=9, labelcolor=INK, loc="upper left", bbox_to_anchor=(0.005, 0.955))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompt-lengths", type=int, nargs="+", default=[1024, 2048])
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=64, help="tokens per block")
    parser.add_argument("--rounds", type=int, default=1, help="times to repeat every configuration")
    parser.add_argument("--time-limit", type=float, help="seconds per configuration of ours (default: none)")
    parser.add_argument("--append", action="store_true", help="keep this device's rows for other prompt lengths")
    parser.add_argument("--results-dir", type=Path, default=RESULTS, help="folder for the CSV and charts")
    parser.add_argument("--redraw", action="store_true", help="only redraw the charts from the CSV in --results-dir")
    args = parser.parse_args()
    if args.redraw:
        plot(pd.read_csv(args.results_dir / "phase6_hf.csv"), args.results_dir / "phase6_hf.png")
        return

    device = best_device()
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device).eval()
    print(f"{MODEL} on {device.type}, {dtype}, {args.block_size} tokens per block, {args.rounds} rounds")
    df = bench(model, AutoTokenizer.from_pretrained(MODEL), args.prompt_lengths, args.new_tokens, args.block_size,
               args.rounds, args.time_limit)

    out_dir = args.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / "phase6_hf.csv"
    if csv.exists():  # keep the rows of other devices
        old = pd.read_csv(csv)
        keep = old.device != device.type
        if args.append:
            keep |= ~old.prompt_tokens.isin(args.prompt_lengths)
        df = pd.concat([old[keep], df], ignore_index=True)
    df.to_csv(csv, index=False, float_format="%.4f")
    plot(df, out_dir / "phase6_hf.png")

    show = ["device", "prompt_tokens", "config", "attention", "policy", "spill", "gpu_budget_pct", "gpu_blocks",
            "prefetch", "ms_per_token", "ms_per_token_min", "ms_per_token_max", "extra_ms_per_token",
            "stall_ms_per_token", "gpu_hit_rate", "moved_mb_per_token", "gpu_cache_mb", "prefill_s",
            "matches_default", "ssd_cache_bypass"] + (["stopped"] if "stopped" in df else [])
    print("\n" + df[show].to_string(index=False, float_format=lambda x: f"{x:.2f}", na_rep="-"))
    print(f"\nAll outputs match the default cache: {bool(df.matches_default.dropna().astype(bool).all())}")
    print(f"Wrote phase6_hf.csv and phase6_hf.png to {out_dir}")


if __name__ == "__main__":
    main()
