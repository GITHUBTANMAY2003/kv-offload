# kv-offload

A small, readable hierarchical KV-cache offloader for LLM inference: keep only the hot KV blocks on the GPU, spill the rest to CPU RAM and SSD, and prefetch them back before the decode loop needs them, so output stays token-for-token identical while one GPU holds a much longer context.

> **Status: work in progress.** This is a learning project. Only the project skeleton exists so far; see [docs/PLAN.md](docs/PLAN.md) for the six-phase plan.

## Setup

```bash
source .venv/bin/activate   # Python 3.11
pip install -r requirements.txt
pip install -e .
pytest
```
