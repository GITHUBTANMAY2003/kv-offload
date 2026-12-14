"""Phase 1: train the from-scratch tiny GPT on Tiny Shakespeare.

Downloads the dataset into data/, trains on CUDA or MPS if available (else CPU) for a
fixed time budget, prints train/val loss as it goes, saves a checkpoint into
checkpoints/, and prints a generated sample at the end.

    python scripts/train_tiny.py               # ~3 minutes
    python scripts/train_tiny.py --minutes 10
"""

from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

import torch

from kvoff.model.tiny_gpt import CharTokenizer, TinyGPT, TinyGPTConfig, generate

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"
DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def load_text() -> str:
    path = DATA_DIR / "tinyshakespeare.txt"
    if not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Downloading Tiny Shakespeare -> {path.relative_to(ROOT)}")
        urllib.request.urlretrieve(DATA_URL, path)
    return path.read_text(encoding="utf-8")


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: torch.device):
    # Random windows of block_size tokens; targets are the same windows shifted by one.
    starts = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[s : s + block_size] for s in starts])  # (B, T)
    y = torch.stack([data[s + 1 : s + 1 + block_size] for s in starts])  # (B, T)
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, splits, block_size, batch_size, eval_iters, device) -> dict[str, float]:
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(eval_iters)
        for i in range(eval_iters):
            x, y = get_batch(data, block_size, batch_size, device)
            _, loss = model(x, y)
            losses[i] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--minutes", type=float, default=3.0, help="training time budget")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval-interval", type=int, default=250, help="steps between loss reports")
    parser.add_argument("--eval-iters", type=int, default=40, help="batches averaged per loss estimate")
    parser.add_argument("--sample-tokens", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()

    text = load_text()
    tok = CharTokenizer.from_text(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n_train = int(0.9 * len(data))
    splits = {"train": data[:n_train], "val": data[n_train:]}

    config = TinyGPTConfig(vocab_size=tok.vocab_size)  # 4 layers, 4 heads, 128 embd, 128 context
    model = TinyGPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    print(f"device={device}  chars={len(text):,}  vocab={tok.vocab_size}  params={model.num_params():,}")
    print(f"config={config.to_dict()}")
    print(f"training for {args.minutes:g} min, batch_size={args.batch_size}")

    budget = args.minutes * 60
    start = time.perf_counter()
    step = 0
    losses = estimate_loss(model, splits, config.block_size, args.batch_size, args.eval_iters, device)
    print(f"step {step:6d} | train {losses['train']:.4f} | val {losses['val']:.4f} | 0s")
    while time.perf_counter() - start < budget:
        x, y = get_batch(splits["train"], config.block_size, args.batch_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        step += 1
        if step % args.eval_interval == 0:
            losses = estimate_loss(model, splits, config.block_size, args.batch_size, args.eval_iters, device)
            elapsed = time.perf_counter() - start
            print(f"step {step:6d} | train {losses['train']:.4f} | val {losses['val']:.4f} | {elapsed:.0f}s")

    losses = estimate_loss(model, splits, config.block_size, args.batch_size, args.eval_iters, device)
    elapsed = time.perf_counter() - start
    print(f"final  {step:6d} | train {losses['train']:.4f} | val {losses['val']:.4f} | {elapsed:.0f}s")

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / "tiny_gpt.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "config": config.to_dict(),
            "chars": tok.chars,
            "step": step,
            "train_loss": losses["train"],
            "val_loss": losses["val"],
        },
        ckpt_path,
    )
    print(f"saved checkpoint -> {ckpt_path.relative_to(ROOT)}")

    # Sample on CPU with a seeded generator so the sample is repeatable.
    model = model.to("cpu")
    g = torch.Generator().manual_seed(args.seed)
    prompt = torch.tensor([tok.encode("\n")], dtype=torch.long)
    out = generate(model, prompt, max_new_tokens=args.sample_tokens, temperature=0.8, generator=g)
    print("\n----- sample -----")
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
