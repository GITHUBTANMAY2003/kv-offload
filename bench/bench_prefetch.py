"""Phase 5 benchmark: synchronous misses (prefetch off) vs async prefetch (prefetch on).

Same setup as bench_offload.py: checkpoints/tiny_gpt.pt, prompt "ROMEO:\\n" + 121
new tokens (128 tokens = 8 blocks), greedy. For each device (CPU, MPS / CUDA if
available), each policy (LRU, attention score) and each GPU budget 2, 3, 4, 6:

* RAM spill: CPU budget = the other blocks.
* SSD spill: CPU budget 1, SSD = the rest.

Every configuration runs with prefetch off and on. The two runs alternate inside
each repeat, so they see the same machine conditions. Columns:

  ms_per_token            median over repeats
  stall_ms_per_token      median total stall: sync moves (fallback) + waiting on prefetches + pin waits
  fallback_stall_ms_per_token / prefetch_wait_ms_per_token / pin_wait_ms_per_token   its parts (medians)
  pin_waits               moves that had to wait for a block pinned by an in-flight copy (one run)
  stall_reduction_pct     (stall off - stall on) / stall off, per configuration
  prefetch_hits / late / wasted / stale / fallbacks           one run's counts
  staging_kib             device memory of the prefetch staging buffers
  outputs_match           tokens identical to the uncached `generate`

Two reference rows per device: "paged" is generate_paged (Phase 3, no manager)
and "all_gpu" is the BlockManager with all 8 blocks on the GPU (no misses), i.e.
the floor that offloading plus prefetch can approach on this implementation.

Outputs: results/phase5_prefetch.csv, results/phase5_stall.png, results/phase5_breakdown.png

    python bench/bench_prefetch.py [--devices cpu mps] [--repeats 5]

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
import numpy as np  # noqa: E402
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
GPU_BUDGETS = [2, 3, 4, 6]
POLICIES = ["lru", "h2o"]
BREAKDOWN = dict(policy="lru", spill="ssd", gpu_blocks=3)  # the representative configuration

COLORS = {"lru": "#257de0", "h2o": "#f47230"}
LABELS = {"lru": "LRU", "h2o": "Attention score (H2O)"}
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
COMPUTE_GRAY, STALL_RED = "#9aa0a6", "#d93a3a"


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def load_model(device):
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=True)
    model = TinyGPT(TinyGPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), CharTokenizer(ckpt["chars"])


def configs(n_blocks):
    for gpu in GPU_BUDGETS:
        yield "ram", gpu, n_blocks - gpu, 0
    for gpu in GPU_BUDGETS:
        if gpu < n_blocks - 1:
            yield "ssd", gpu, 1, n_blocks - gpu - 1


def timed(fn, device):
    sync(device)
    t0 = time.perf_counter()
    out = fn()
    sync(device)
    return out, time.perf_counter() - t0


def bench_device(device, cfg, warmup, repeats):
    model, tok = load_model(device)
    prompt = torch.tensor([tok.encode(PROMPT)], device=device)
    new = TOTAL - prompt.shape[1]
    block_size = cfg.get("block_size", 16)
    n_blocks = -(-TOTAL // block_size)
    base = generate(model, prompt, new, temperature=0).cpu()

    rows = []
    times = [timed(lambda: generate_paged(model, prompt, new, temperature=0, block_size=block_size), device)[1]
             for _ in range(warmup + repeats)][warmup:]
    rows.append(dict(device=device.type, policy="paged", spill="none", gpu_blocks=n_blocks, prefetch=False,
                     ms_per_token=1000 * statistics.median(times) / new, stall_ms_per_token=0.0, outputs_match=True))
    with BlockManager(model.config, n_blocks, 0, 0, block_size=block_size, device=device) as mgr:
        runs = [timed(lambda: generate_offloaded(model, prompt, new, temperature=0, manager=mgr), device)
                for _ in range(warmup + repeats)][warmup:]
    rows.append(dict(device=device.type, policy="all_gpu", spill="none", gpu_blocks=n_blocks, prefetch=False,
                     ms_per_token=1000 * statistics.median(t for _, t in runs) / new, stall_ms_per_token=0.0,
                     outputs_match=torch.equal(runs[-1][0].cpu(), base)))

    for policy in POLICIES:
        for spill, gpu, cpu, ssd in configs(n_blocks):
            mgrs = {pf: BlockManager.from_config(cfg, model.config, device=device, gpu_blocks=gpu, cpu_blocks=cpu,
                                                 ssd_blocks=ssd, policy=policy, prefetch=pf,
                                                 scratch_dir=ROOT / cfg["scratch_dir"]) for pf in (False, True)}
            samples = {pf: dict(t=[], stall=[], fb=[], wait=[], pin=[]) for pf in mgrs}
            last = {}
            try:
                for i in range(warmup + repeats):
                    for pf, mgr in mgrs.items():  # alternate off / on
                        mgr.reset_stats()
                        out, t = timed(lambda: generate_offloaded(model, prompt, new, temperature=0, manager=mgr),
                                       device)
                        if i >= warmup:
                            s = mgr.stats
                            samples[pf]["t"].append(t)
                            samples[pf]["stall"].append(s.total_stall_s)
                            samples[pf]["fb"].append(s.stall_s)
                            samples[pf]["wait"].append(s.stall_prefetch_ready_s + s.stall_prefetch_late_s)
                            samples[pf]["pin"].append(s.stall_pin_wait_s)
                        last[pf] = (out.cpu(), mgr.stats.as_dict(), mgr.staging_bytes)
            finally:
                for mgr in mgrs.values():
                    mgr.close()
            for pf in (False, True):
                out, s, staging = last[pf]
                med = {k: statistics.median(v) for k, v in samples[pf].items()}
                rows.append(dict(
                    device=device.type, policy=policy, spill=spill, gpu_blocks=gpu, cpu_blocks=cpu,
                    ssd_blocks=ssd, prefetch=pf, ms_per_token=1000 * med["t"] / new,
                    stall_ms_per_token=1000 * med["stall"] / new,
                    fallback_stall_ms_per_token=1000 * med["fb"] / new,
                    prefetch_wait_ms_per_token=1000 * med["wait"] / new,
                    pin_wait_ms_per_token=1000 * med["pin"] / new, pin_waits=s["pin_waits"],
                    gpu_hit_rate=s["gpu_hit_rate"], prefetch_issued=s["prefetch_issued"],
                    prefetch_hits=s["prefetch_hits"], prefetch_late=s["prefetch_late"],
                    prefetch_wasted=s["prefetch_wasted"], prefetch_stale=s["prefetch_stale"],
                    fallbacks=s["fallbacks"], blocks_moved=sum(v for k, v in s.items() if k.startswith("blocks_")),
                    bypass_reads=s["bypass_reads"], staging_kib=staging / 1024,
                    outputs_match=torch.equal(out, base)))
            off, on = rows[-2], rows[-1]
            red = 100 * (off["stall_ms_per_token"] - on["stall_ms_per_token"]) / off["stall_ms_per_token"] \
                if off["stall_ms_per_token"] > 0 else float("nan")
            on["stall_reduction_pct"] = red
            print(f"  {device.type:4s} {policy:4s} {spill:3s} gpu={gpu}: "
                  f"off {off['ms_per_token']:.2f} ms/tok stall {off['stall_ms_per_token']:.3f} | "
                  f"on {on['ms_per_token']:.2f} ms/tok stall {on['stall_ms_per_token']:.3f} ({red:.0f}% less), "
                  f"hits {on['prefetch_hits']} late {on['prefetch_late']} wasted {on['prefetch_wasted']} "
                  f"match {off['outputs_match'] and on['outputs_match']}")
    return rows


def _style(ax, title, ylabel, xlabel=True):
    ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    if xlabel:
        ax.set_xlabel("GPU budget (blocks; sequence = 8 blocks)", color=TEXT2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_stall(df, path):
    runs = df[~df.policy.isin(["paged", "all_gpu"])]
    devices = list(dict.fromkeys(runs.device))
    spills = [("ram", "spill to CPU RAM"), ("ssd", "spill to SSD (CPU = 1 block)")]
    fig, axes = plt.subplots(len(devices), 2, figsize=(12, 3.9 * len(devices)), squeeze=False)
    for r, dev in enumerate(devices):
        for c, (spill, label) in enumerate(spills):
            ax = axes[r][c]
            d = runs[(runs.device == dev) & (runs.spill == spill)]
            for policy in POLICIES:
                col = COLORS[policy]
                off = d[(d.policy == policy) & (~d.prefetch)].sort_values("gpu_blocks")
                on = d[(d.policy == policy) & (d.prefetch)].sort_values("gpu_blocks")
                ax.plot(off.gpu_blocks, off.stall_ms_per_token, color=col, linewidth=2, marker="o", markersize=7,
                        markeredgecolor=SURFACE, markeredgewidth=2, label=f"{LABELS[policy]}, prefetch off")
                ax.plot(on.gpu_blocks, on.stall_ms_per_token, color=col, linewidth=1.5, linestyle=(0, (4, 3)),
                        marker="s", markersize=8, markerfacecolor=SURFACE, markeredgecolor=col, markeredgewidth=2,
                        label=f"{LABELS[policy]}, prefetch on")
            _style(ax, f"{dev.upper()}, {label}", "stall (ms per token)", xlabel=(r == len(devices) - 1))
            ax.set_xticks(GPU_BUDGETS)
            ax.set_ylim(bottom=0)
    fig.suptitle("Stall per token: synchronous misses (prefetch off) vs async prefetch (on)", color=TEXT,
                 fontsize=12, x=0.01, ha="left")
    fig.legend(*axes[0][0].get_legend_handles_labels(), ncol=4, frameon=False, labelcolor=TEXT, fontsize=8,
               loc="upper left", bbox_to_anchor=(0.005, 1 - 0.3 / fig.get_figheight()))  # above the plots, off the lines
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_breakdown(df, path):
    devices = list(dict.fromkeys(df.device))
    b = BREAKDOWN
    fig, axes = plt.subplots(1, len(devices), figsize=(5.2 * len(devices), 4.4), squeeze=False)
    for ax, dev in zip(axes[0], devices):
        d = df[(df.device == dev) & (df.policy == b["policy"]) & (df.spill == b["spill"])
               & (df.gpu_blocks == b["gpu_blocks"])].sort_values("prefetch")
        paged = df[(df.device == dev) & (df.policy == "paged")].ms_per_token.iloc[0]
        all_gpu = df[(df.device == dev) & (df.policy == "all_gpu")].ms_per_token.iloc[0]
        stall = d.stall_ms_per_token.to_numpy()
        compute = d.ms_per_token.to_numpy() - stall
        x = np.arange(2)
        ax.bar(x, compute, width=0.5, color=COMPUTE_GRAY, label="compute and everything else",
               edgecolor=SURFACE, linewidth=2)
        ax.bar(x, stall, width=0.5, bottom=compute, color=STALL_RED, label="stall (waiting on blocks)",
               edgecolor=SURFACE, linewidth=2)
        for xi, c, s in zip(x, compute, stall):
            ax.text(xi, c + s, f"{c + s:.2f} ms\n(stall {s:.2f})", ha="center", va="bottom", color=TEXT, fontsize=8)
        ax.axhline(all_gpu, color=TEXT2, linestyle=(0, (4, 3)), linewidth=1,
                   label=f"manager, all blocks on GPU ({all_gpu:.2f} ms)")
        ax.axhline(paged, color=TEXT2, linestyle=(0, (1, 2)), linewidth=1,
                   label=f"Phase 3 paged cache, no manager ({paged:.2f} ms)")
        ax.set_xticks(x, ["prefetch off", "prefetch on"])
        ax.set_xlim(-0.6, 1.6)
        _style(ax, f"{dev.upper()}: {LABELS[b['policy']]}, GPU {b['gpu_blocks']}, "
                   f"{'SSD' if b['spill'] == 'ssd' else 'RAM'} spill", "ms per token", xlabel=False)
        ax.set_ylim(0, max(d.ms_per_token.max(), paged) * 1.45)
        ax.legend(frameon=False, labelcolor=TEXT, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def draw(df, out_dir):
    plot_stall(df, out_dir / "phase5_stall.png")
    plot_breakdown(df, out_dir / "phase5_breakdown.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(ROOT / "configs" / "offload_small.yaml"))
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--devices", nargs="+")
    parser.add_argument("--results-dir", type=Path, default=RESULTS, help="folder for the CSV and charts")
    parser.add_argument("--redraw", action="store_true", help="only redraw the charts from the CSV in --results-dir")
    args = parser.parse_args()
    if args.redraw:
        draw(pd.read_csv(args.results_dir / "phase5_prefetch.csv"), args.results_dir)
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
    csv = out_dir / "phase5_prefetch.csv"
    if args.devices and csv.exists():  # keep the other devices' rows from the previous run
        old = pd.read_csv(csv)
        old = old[~old.device.isin([d.type for d in devices])]
        df = pd.concat([old, df], ignore_index=True)
        order = {"cpu": 0, "mps": 1, "cuda": 2}
        df = df.sort_values("device", key=lambda c: c.map(order), kind="stable").reset_index(drop=True)
    df.to_csv(csv, index=False, float_format="%.4f")
    draw(df, out_dir)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    show = ["device", "policy", "spill", "gpu_blocks", "prefetch", "ms_per_token", "stall_ms_per_token",
            "stall_reduction_pct", "prefetch_hits", "prefetch_late", "prefetch_wasted", "fallbacks", "pin_waits", "staging_kib",
            "outputs_match"]
    print("\n" + df[show].to_string(index=False, float_format=lambda x: f"{x:.2f}", na_rep="-"))
    print(f"\nAll outputs match the uncached baseline: {bool(df['outputs_match'].all())}")
    print(f"Wrote phase5_prefetch.csv, phase5_stall.png, phase5_breakdown.png to {out_dir}")


if __name__ == "__main__":
    main()
