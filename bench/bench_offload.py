"""Phase 4 benchmark: three-tier KV block manager (GPU / CPU / SSD), LRU vs attention-score (H2O) eviction.

Loads checkpoints/tiny_gpt.pt and generates the full 128-token context
(prompt "ROMEO:\\n" + 121 new tokens, greedy), i.e. 8 blocks of 16 tokens.
For each device (CPU, and MPS / CUDA if available) and each policy:

* RAM spill: GPU budget 2, 3, 4, 6, 8 blocks; CPU budget = the other blocks.
* SSD spill: GPU budget 2, 3, 4, 6; CPU budget 1; SSD = the rest, so blocks
  must go to disk.

Every move is synchronous (no prefetch yet), so stall time is the wall time
decoding spent waiting on block moves. Columns:

  ms_per_token       median over repeats, whole generate_offloaded call / new tokens
  gpu_hit_rate       block reads (per layer) that found the block on the GPU
  blocks_/bytes_X_to_Y   blocks / bytes moved between each pair of tiers (one run)
  stall_ms_per_token median stall time / new tokens
  outputs_match      tokens identical to the uncached `generate` baseline
  peak_kib_X         most KV memory held on tier X at once (KiB)
  score_readbacks    host syncs to read the H2O scores back (one run; at most one per forward pass)

A "paged" reference row per device gives generate_paged's ms/token (all on GPU, no manager).

Outputs: results/phase4_offload.csv, results/phase4_hit_rate.png, results/phase4_stall.png

    python bench/bench_offload.py [--config configs/offload_small.yaml] [--devices mps]

With --devices, only those devices are rerun; their rows replace the old ones in
the existing CSV and the charts are redrawn from the merged table.
With --redraw, nothing is run: the charts are redrawn from the CSV in --results-dir.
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
import yaml  # noqa: E402

from kvoff.manager import BlockManager  # noqa: E402
from kvoff.model.tiny_gpt import CharTokenizer, TinyGPT, TinyGPTConfig, generate, generate_offloaded, generate_paged  # noqa: E402,E501

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints" / "tiny_gpt.pt"
RESULTS = ROOT / "results"
PROMPT = "ROMEO:\n"
TOTAL = 128
GPU_BUDGETS = [2, 3, 4, 6, 8]
POLICIES = ["lru", "h2o"]

# Chart colors: categorical slots 1 and 2 (blue, orange) as in the earlier phases; text inks.
COLORS = {"lru": "#257de0", "h2o": "#f47230"}
LABELS = {"lru": "LRU", "h2o": "Attention score (H2O)"}
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def load_model(device):
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=True)
    model = TinyGPT(TinyGPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), CharTokenizer(ckpt["chars"])


def run_configs(n_blocks: int):
    for gpu in GPU_BUDGETS:
        yield "ram", gpu, n_blocks - gpu, 0
    for gpu in GPU_BUDGETS:
        if gpu < n_blocks - 1:
            yield "ssd", gpu, 1, n_blocks - gpu - 1


def bench_device(device, cfg, warmup, repeats):
    model, tok = load_model(device)
    prompt = torch.tensor([tok.encode(PROMPT)], device=device)
    new = TOTAL - prompt.shape[1]
    block_size = cfg.get("block_size", 16)
    n_blocks = -(-TOTAL // block_size)
    base = generate(model, prompt, new, temperature=0).cpu()

    rows = []
    # Reference: Phase 3 paged cache, everything on the GPU, no tier manager.
    times = []
    for i in range(warmup + repeats):
        sync(device)
        t0 = time.perf_counter()
        out = generate_paged(model, prompt, new, temperature=0, block_size=block_size)
        sync(device)
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    rows.append(dict(device=device.type, policy="paged", spill="none", gpu_blocks=n_blocks, cpu_blocks=0,
                     ssd_blocks=0, ms_per_token=1000 * statistics.median(times) / new, gpu_hit_rate=1.0,
                     stall_ms_per_token=0.0, outputs_match=torch.equal(out.cpu(), base)))

    for policy in POLICIES:
        for spill, gpu, cpu, ssd in run_configs(n_blocks):
            mgr = BlockManager.from_config(cfg, model.config, device=device, gpu_blocks=gpu, cpu_blocks=cpu,
                                           ssd_blocks=ssd, policy=policy, scratch_dir=ROOT / cfg["scratch_dir"])
            times, stalls = [], []
            with mgr:
                for i in range(warmup + repeats):
                    mgr.reset_stats()
                    readbacks0 = getattr(mgr.policy, "readbacks", 0)
                    sync(device)
                    t0 = time.perf_counter()
                    out = generate_offloaded(model, prompt, new, temperature=0, manager=mgr)
                    sync(device)
                    if i >= warmup:
                        times.append(time.perf_counter() - t0)
                        stalls.append(mgr.stats.stall_s)
                s = mgr.stats.as_dict()
                bypass = mgr.ssd.cache_bypass
                readbacks = getattr(mgr.policy, "readbacks", 0) - readbacks0
            row = dict(device=device.type, policy=policy, spill=spill, gpu_blocks=gpu, cpu_blocks=cpu,
                       ssd_blocks=ssd, ms_per_token=1000 * statistics.median(times) / new,
                       gpu_hit_rate=s.pop("gpu_hit_rate"),
                       stall_ms_per_token=1000 * statistics.median(stalls) / new,
                       outputs_match=torch.equal(out.cpu(), base))
            s.pop("stall_s")
            for t in ("gpu", "cpu", "ssd"):
                row[f"peak_kib_{t}"] = s.pop(f"peak_blocks_{t}") * mgr.bytes_per_block / 1024
            row.update(s)
            row["score_readbacks"] = readbacks
            row["ssd_cache_bypass"] = bypass if ssd else ""
            rows.append(row)
            print(f"  {device.type:4s} {policy:4s} {spill:3s} gpu={gpu} cpu={cpu} ssd={ssd}: "
                  f"{row['ms_per_token']:.2f} ms/tok, hit {row['gpu_hit_rate']:.3f}, "
                  f"stall {row['stall_ms_per_token']:.2f} ms/tok, match={row['outputs_match']}")
    return rows


def _style(ax, title, ylabel):
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.set_xlabel("GPU budget (blocks of 16 tokens; sequence = 8 blocks)", color=TEXT2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)
    ax.set_xticks(GPU_BUDGETS)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _plot_policy_lines(ax, df, column, scale=1.0, ssd_line=True):
    for policy in POLICIES:
        ram = df[(df.policy == policy) & (df.spill == "ram")].sort_values("gpu_blocks")
        ssd = df[(df.policy == policy) & (df.spill == "ssd")].sort_values("gpu_blocks")
        c = COLORS[policy]
        ax.plot(ram.gpu_blocks, ram[column] * scale, color=c, linewidth=2, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=2, label=f"{LABELS[policy]}, spill to CPU", zorder=3)
        ax.plot(ssd.gpu_blocks, ssd[column] * scale, color=c, linewidth=1.5,
                linestyle=(0, (4, 3)) if ssd_line else "none", marker="s",  # a 0-width dash crashes matplotlib 3.10
                markersize=8 if ssd_line else 13, markerfacecolor="none", markeredgecolor=c, markeredgewidth=2,
                label=f"{LABELS[policy]}, spill to SSD (CPU = 1 block)", zorder=3)


def plot_hit_rate(df, path):
    d = df[df.device == df.device.iloc[-1]]  # hit rate does not depend on the device; use the last one
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    _plot_policy_lines(ax, d, "gpu_hit_rate", scale=100, ssd_line=False)
    ax.text(0.99, 0.02, "SSD runs (hollow squares) land exactly on the CPU-spill points:\n"
            "the policy decides what leaves the GPU; the tier below does not change it.",
            transform=ax.transAxes, ha="right", va="bottom", color=TEXT2, fontsize=8)
    _style(ax, f"GPU hit rate vs GPU budget ({d.device.iloc[0].upper()}, 128 tokens, dense attention)",
           "GPU hit rate (% of block reads)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, labelcolor=TEXT, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_stall(df, path):
    devices = list(dict.fromkeys(df.device))
    fig, axes = plt.subplots(1, len(devices), figsize=(6.5 * len(devices), 4.5), squeeze=False)
    for ax, dev in zip(axes[0], devices):
        _plot_policy_lines(ax, df[df.device == dev], "stall_ms_per_token")
        _style(ax, f"Stall time per token ({dev.upper()}, synchronous moves)", "stall (ms per token)")
        ax.set_ylim(bottom=0)
    axes[0][0].legend(frameon=False, labelcolor=TEXT, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def draw(df, out_dir):
    runs = df[df.policy != "paged"]
    plot_hit_rate(runs, out_dir / "phase4_hit_rate.png")
    plot_stall(runs, out_dir / "phase4_stall.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(ROOT / "configs" / "offload_small.yaml"))
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--devices", nargs="+", help="only rerun these devices (cpu, mps, cuda) and merge")
    parser.add_argument("--results-dir", type=Path, default=RESULTS, help="folder for the CSV and charts")
    parser.add_argument("--redraw", action="store_true", help="only redraw the charts from the CSV in --results-dir")
    args = parser.parse_args()
    if args.redraw:
        draw(pd.read_csv(args.results_dir / "phase4_offload.csv"), args.results_dir)
        return
    if not CKPT.exists():
        raise SystemExit(f"{CKPT.relative_to(ROOT)} not found: run scripts/train_tiny.py first")
    cfg = yaml.safe_load(Path(args.config).read_text())

    devices = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    if args.devices:
        devices = [d for d in devices if d.type in args.devices]

    rows = []
    for dev in devices:
        print(f"Benchmarking on {dev.type} (warmup={args.warmup}, repeats={args.repeats})")
        rows += bench_device(dev, cfg, args.warmup, args.repeats)

    out_dir = args.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    csv = out_dir / "phase4_offload.csv"
    if args.devices and csv.exists():  # keep the other devices' rows from the previous run
        old = pd.read_csv(csv)
        old = old[~old.device.isin([d.type for d in devices])]
        df = pd.concat([old, df], ignore_index=True)
        order = {"cpu": 0, "mps": 1, "cuda": 2}
        df = df.sort_values("device", key=lambda c: c.map(order), kind="stable").reset_index(drop=True)
    df.to_csv(csv, index=False, float_format="%.4f")
    draw(df, out_dir)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    show = ["device", "policy", "spill", "gpu_blocks", "cpu_blocks", "ssd_blocks", "ms_per_token", "gpu_hit_rate",
            "stall_ms_per_token", "blocks_gpu_to_cpu", "blocks_cpu_to_gpu", "blocks_cpu_to_ssd", "blocks_ssd_to_gpu",
            "bypass_reads", "score_readbacks", "outputs_match", "peak_kib_gpu", "peak_kib_cpu", "peak_kib_ssd"]
    print("\n" + df[show].to_string(index=False, float_format=lambda x: f"{x:.2f}", na_rep="-"))
    methods = sorted(set(m for m in df.get("ssd_cache_bypass", pd.Series(dtype=str)).dropna() if m))
    print(f"\nSSD file-cache bypass: {', '.join(methods) or 'n/a'}")
    print(f"All outputs match the uncached baseline: {bool(df['outputs_match'].all())}")
    print(f"Wrote phase4_offload.csv, phase4_hit_rate.png, phase4_stall.png to {out_dir}")


if __name__ == "__main__":
    main()
