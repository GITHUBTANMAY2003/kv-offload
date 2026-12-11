"""Phase 2 benchmark: generation with vs without the naive KV cache.

Loads checkpoints/tiny_gpt.pt and, on CPU and (if available) MPS, times greedy
generation for total lengths of 32, 64 and 128 tokens:

  * uncached: kvoff.model.tiny_gpt.generate        (re-runs the whole sequence each step)
  * cached:   kvoff.model.tiny_gpt.generate_cached (prefill once, then one token per step)

Outputs:
  results/phase2_kv_cache.csv     one row per (device, length): ms/token, speedup, cache KiB, outputs match
  results/phase2_step_times.csv   time of every decode step, for both versions
  results/phase2_speedup.png      speedup vs total length, per device
  results/phase2_step_time.png    step time vs sequence position, per device (longest length)

    python bench/bench_kv_cache.py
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
from kvoff.model.tiny_gpt import CharTokenizer, TinyGPT, TinyGPTConfig, generate, generate_cached  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints" / "tiny_gpt.pt"
RESULTS = ROOT / "results"
PROMPT = "ROMEO:\n"

# Chart colors: validated categorical slots 1 and 2 (blue, orange), text inks.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def load_model(device: torch.device) -> tuple[TinyGPT, CharTokenizer]:
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=True)
    model = TinyGPT(TinyGPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), CharTokenizer(ckpt["chars"])


def time_call(fn, device: torch.device) -> float:
    sync(device)
    t0 = time.perf_counter()
    fn()
    sync(device)
    return time.perf_counter() - t0


@torch.no_grad()
def step_times_uncached(model: TinyGPT, prompt: torch.Tensor, new: int, device) -> list[float]:
    """Same loop as `generate` (greedy, no crop needed since total <= block_size), timing each step."""
    idx, times = prompt, []
    for _ in range(new):
        sync(device)
        t0 = time.perf_counter()
        logits, _ = model(idx)
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        idx = torch.cat([idx, next_id], dim=1)
        sync(device)
        times.append(time.perf_counter() - t0)
    return times


@torch.no_grad()
def step_times_cached(model: TinyGPT, prompt: torch.Tensor, new: int, device) -> tuple[list[float], int, int]:
    """Same loop as `generate_cached` (greedy), timing each step. Step 0 is the prefill."""
    cache = KVCache(model.config.n_layer)
    times = []
    sync(device)
    t0 = time.perf_counter()
    logits, _ = model(prompt, cache=cache, start_pos=0)
    next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    sync(device)
    times.append(time.perf_counter() - t0)
    for _ in range(new - 1):
        sync(device)
        t0 = time.perf_counter()
        logits, _ = model(next_id, cache=cache, start_pos=len(cache))
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        sync(device)
        times.append(time.perf_counter() - t0)
    return times, len(cache), cache.nbytes()


def bench_device(device: torch.device, lengths, warmup: int, repeats: int):
    model, tok = load_model(device)
    prompt = torch.tensor([tok.encode(PROMPT)], device=device)
    P = prompt.shape[1]
    summary, steps = [], []
    for L in lengths:
        new = L - P
        run_u = lambda: generate(model, prompt, new, temperature=0)  # noqa: E731
        run_c = lambda: generate_cached(model, prompt, new, temperature=0)  # noqa: E731

        match = torch.equal(run_u().cpu(), run_c().cpu())
        for _ in range(warmup):
            run_u(), run_c()
        t_u = statistics.median(time_call(run_u, device) for _ in range(repeats))
        t_c = statistics.median(time_call(run_c, device) for _ in range(repeats))

        # Per-step timings: median over `repeats` runs, step by step.
        per_u = [step_times_uncached(model, prompt, new, device) for _ in range(repeats)]
        per_c_runs = [step_times_cached(model, prompt, new, device) for _ in range(repeats)]
        per_c = [r[0] for r in per_c_runs]
        cache_tokens, cache_bytes = per_c_runs[0][1], per_c_runs[0][2]
        for i in range(new):
            pos = P + i  # position of the token this step produces
            steps.append(dict(device=device.type, total_len=L, step=i, position=pos, mode="uncached",
                              ms=1000 * statistics.median(r[i] for r in per_u)))
            steps.append(dict(device=device.type, total_len=L, step=i, position=pos, mode="cached",
                              ms=1000 * statistics.median(r[i] for r in per_c)))

        summary.append(dict(
            device=device.type, total_len=L, prompt_len=P, new_tokens=new,
            uncached_ms_per_tok=1000 * t_u / new, cached_ms_per_tok=1000 * t_c / new,
            speedup=t_u / t_c, cache_tokens=cache_tokens, cache_kib=cache_bytes / 1024,
            outputs_match=match,
        ))
        print(f"  {device.type:4s} L={L:3d}  uncached {1000 * t_u / new:7.3f} ms/tok  "
              f"cached {1000 * t_c / new:7.3f} ms/tok  speedup {t_u / t_c:5.2f}x  match={match}")
    return summary, steps


def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_speedup(df: pd.DataFrame, path: Path) -> None:
    devices = list(df["device"].unique())
    lengths = sorted(df["total_len"].unique())
    colors = {"cpu": BLUE, "mps": ORANGE}
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    width = 0.8 / len(devices)
    for j, dev in enumerate(devices):
        sub = df[df["device"] == dev].set_index("total_len").loc[lengths]
        xs = [i + (j - (len(devices) - 1) / 2) * width for i in range(len(lengths))]
        bars = ax.bar(xs, sub["speedup"], width=width - 0.03, color=colors.get(dev, BLUE), label=dev.upper())
        for b, v in zip(bars, sub["speedup"]):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}×", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.axhline(1.0, color=TEXT2, linewidth=1, linestyle="--")
    ax.set_xticks(range(len(lengths)), [str(L) for L in lengths])
    ax.set_xlabel("Total sequence length (tokens)", color=TEXT)
    ax.set_ylabel("Speedup (uncached ÷ cached time)", color=TEXT)
    ax.set_title("KV cache speedup for greedy generation, tiny GPT", color=TEXT, loc="left", fontsize=11)
    style(ax)
    ax.legend(frameon=False, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_step_time(steps: pd.DataFrame, path: Path) -> None:
    L = steps["total_len"].max()
    devices = list(steps["device"].unique())
    fig, axes = plt.subplots(1, len(devices), figsize=(5.5 * len(devices), 4), dpi=150, squeeze=False)
    for ax, dev in zip(axes[0], devices):
        sub = steps[(steps["device"] == dev) & (steps["total_len"] == L)]
        for mode, color in [("uncached", BLUE), ("cached", ORANGE)]:
            s = sub[sub["mode"] == mode]
            # Skip step 0 (the prefill for "cached", the same prompt pass for "uncached") in the line;
            # it processes the whole prompt and is not a single-token decode step.
            s = s[s["step"] > 0]
            ax.plot(s["position"], s["ms"], color=color, linewidth=2, label=mode)
            ax.annotate(mode, (s["position"].iloc[-1], s["ms"].iloc[-1]), xytext=(4, 0),
                        textcoords="offset points", color=TEXT, fontsize=8, va="center")
        ax.set_title(f"{dev.upper()}, total length {L}", color=TEXT, loc="left", fontsize=10)
        ax.set_xlabel("Position of generated token", color=TEXT)
        ax.set_ylabel("Decode step time (ms)", color=TEXT)
        ax.set_ylim(bottom=0)
        style(ax)
        ax.legend(frameon=False, labelcolor=TEXT, loc="lower right")
    fig.suptitle("Per-step decode time vs sequence position (prefill step excluded)", color=TEXT,
                 x=0.01, ha="left", fontsize=11)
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

    summary, steps = [], []
    for dev in devices:
        print(f"Benchmarking on {dev.type} (warmup={args.warmup}, repeats={args.repeats})")
        s, st = bench_device(dev, args.lengths, args.warmup, args.repeats)
        summary += s
        steps += st

    RESULTS.mkdir(exist_ok=True)
    df = pd.DataFrame(summary)
    steps_df = pd.DataFrame(steps)
    df.to_csv(RESULTS / "phase2_kv_cache.csv", index=False, float_format="%.4f")
    steps_df.to_csv(RESULTS / "phase2_step_times.csv", index=False, float_format="%.4f")
    plot_speedup(df, RESULTS / "phase2_speedup.png")
    plot_step_time(steps_df, RESULTS / "phase2_step_time.png")

    print("\nResults (ms per generated token, median of repeats):")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nAll cached outputs match uncached: {bool(df['outputs_match'].all())}")
    print(f"Wrote results/phase2_kv_cache.csv, phase2_step_times.csv, phase2_speedup.png, phase2_step_time.png")


if __name__ == "__main__":
    main()
