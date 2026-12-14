# KV-Cache Offloader — Project Plan

Dec 4, 2026 · @Tanmay

## The problem

Long-context LLM serving runs out of GPU memory because of the KV cache, not because of the model weights.

A transformer writes one token at a time. Each new token has to attend to every earlier token, so the model needs each earlier token's Key (K) and Value (V) vectors. Recomputing those for the whole history on every step is wasteful, so servers keep them in GPU memory. That stored set is the KV cache.

The cache grows with every token, every layer and every request:

```latex
\text{KV bytes} = 2 \times L \times H_{kv} \times d_{head} \times T \times b
```

Here L is the number of layers, H\_kv the number of KV heads, d\_head the head size, T the number of tokens and b the bytes per value (2 for fp16). The 2 is for K and V.

For Llama-3-70B (L = 80, H\_kv = 8, d\_head = 128, fp16), that works out to about 320 KB per token, or roughly 40 GB for one 128k-token request. An H100 has 80 GB, and the weights already need most of it. Long-running agents, with huge chat histories, tool outputs and documents, hit this limit first.

The key observation: at any moment, most of those cached blocks aren't being used much. Old turns, tool dumps and the middle of a long document get little attention weight. Keeping them in the most expensive memory on the machine is the waste we're going after.

## Business logic

GPU memory is the bottleneck that decides how many users one GPU can serve, so freeing it up turns directly into lower cost per request.

- **Who has this problem:** anyone serving LLMs with long contexts: coding agents, document Q&A, customer-support agents with long histories, multi-turn chat products.
- **What it costs them today:** when the KV cache fills VRAM, a server has three options. It can reject or queue new requests, cut the context, or buy more GPUs. All three cost money or quality.
- **What the offloader changes:** inactive blocks move to CPU RAM, which is about 10x cheaper per GB, and to NVMe SSD, about 100x cheaper. VRAM holds only the hot blocks, so one GPU fits more concurrent sessions or longer contexts.
- **The catch we must beat:** moving data is slow. PCIe from CPU to GPU runs in the tens of GB/s, and an SSD is slower still. If the decode loop waits for a block, latency goes up and the savings are gone. The whole engineering challenge is moving data without the model ever waiting on it.
- **How a company measures success:** more sessions per GPU, or longer context per session, while time per output token stays close to the all-in-VRAM baseline.

Real systems doing this today include vLLM (CPU swap), LMCache and NVIDIA Dynamo's KV block manager. Our project is a small, readable version of the same idea.

## What we are building

We're building a KV-cache manager that treats GPU, CPU RAM and SSD like a cache hierarchy and moves blocks between them without slowing decoding.

&#91;embedded content: three-tier KV cache · evict down, prefetch up\]

Cold blocks are evicted downward; the prefetcher pulls the next layer's blocks back up before the decode loop asks for them.

The four ideas that make it work:

1. **Paging:** the cache is split into fixed-size blocks (e.g. 16 tokens each), tracked by a block table, so any block can be moved on its own.
2. **Placement:** each tier has a size budget. When the GPU tier is full, the manager picks a block to move down.
3. **Eviction policy:** decides which block is cold. We start with least-recently-used, then use attention scores (H2O), always keeping the first few tokens on the GPU because the model attends to them heavily (attention sinks).
4. **Prefetch:** decoding goes layer by layer, so we know what's needed next. A background worker copies layer i+1's blocks up while layer i computes.

## Tech stack and hardware

Everything is in Python and PyTorch, developed on the MacBook Air M1, with final benchmarks on a free Google Colab T4 GPU.

| Layer | Choice | Why |
| --- | --- | --- |
| Language | Python 3.11 | Same as every inference stack; fast to iterate |
| Tensors and GPU | PyTorch (MPS on Mac, CUDA on Colab) | Gives devices, pinned memory and CUDA streams |
| "GPU" tier | Tensors on MPS or CUDA with a fixed block budget we set | Simulates a full H100 at small scale |
| CPU tier | Pinned host-memory tensors | Pinned memory is what allows async copies to the GPU |
| SSD tier | `numpy.memmap` files, one per layer | Real disk reads and writes, no extra library |
| Background transfers | `threading` + `queue`; CUDA streams on Colab | Overlaps copying with compute |
| Real model | Hugging Face `transformers` with Qwen2.5-0.5B or TinyLlama-1.1B | Small enough for 8 GB RAM; same architecture as big models |
| Tests | `pytest` | Checks the output matches the no-offload baseline |
| Benchmarks and plots | `time.perf_counter`, `pandas`, `matplotlib` | Tokens/sec, stall time, hit rates |
| Config | YAML files | Change tier sizes and policies without editing code |

On the M1, GPU and CPU share the same physical memory, so moving data between them isn't a real transfer. The Mac is for building and correctness; transfer and stall numbers come from the Colab T4. No paid hardware is needed.

## Repo structure and file types

One GitHub repo, `kv-offload`. Code is in `.py`, write-ups in `.md`, configs in `.yaml`, experiments in `.ipynb` and results in `.csv` plus `.png` charts.

```
kv-offload/
  README.md               # pitch, architecture diagram, headline results
  docs/
    01-attention.md       # phase write-ups, one per phase
    02-kv-cache.md
    ...
    DESIGN.md             # architecture and design decisions
    BENCHMARKS.md         # method + results tables
  kvoff/
    model/tiny_gpt.py     # phase 1: transformer from scratch
    cache/naive.py        # phase 2: simple KV cache
    cache/paged.py        # phase 3: block pool + block table
    tiers/gpu.py, cpu.py, ssd.py   # phase 4: the three tiers
    manager.py            # phase 4: placement + eviction
    policies/lru.py, h2o.py        # eviction rules
    prefetch.py           # phase 5: background mover
    hf_cache.py           # phase 6: plug-in for Hugging Face models
  configs/*.yaml
  tests/                  # pytest: correctness vs baseline
  bench/                  # benchmark scripts
  notebooks/kv_offload_t4_benchmark.ipynb
  results/*.csv, *.png
```

## Six phases

Plan on 2 to 3 weeks in total. Phases 1 to 3 are where you learn the concepts; phases 4 to 6 are the engineering that goes on your resume. Don't start a phase until the previous one meets its done-check.

| # | Phase | What you build | You learn | Done when |
| --- | --- | --- | --- | --- |
| 1 | Transformer from scratch | A tiny GPT (about 4 layers) with attention, causal mask and multi-head, trained on a small text file | Q, K, V and why attention works (*Attention Is All You Need*) | It generates readable text, and you can explain every tensor shape |
| 2 | Naive KV cache | A per-layer K/V store that grows each step; decoding reuses it | Why the cache exists and what is actually stored | Output is identical with and without the cache, with a measured speedup |
| 3 | Paged KV cache | Fixed-size blocks (e.g. 16 tokens), a block pool and a per-request block table | PagedAttention (vLLM): no fragmentation, blocks can be moved | Same output as phase 2; several requests share one pool |
| 4 | Three-tier manager | GPU, CPU and SSD tiers with size budgets; eviction (LRU first, then attention-score based like H2O, keeping attention sinks) | Memory hierarchy, eviction policies, cache hit rates | Context longer than the GPU budget still produces correct output |
| 5 | Async prefetch | A background thread (CUDA streams on Colab) that loads layer i+1's blocks while layer i computes | Overlapping transfer with compute: the "no stall" part | Measured stall time drops close to zero against synchronous loading |
| 6 | Real model + benchmarks | Hugging Face custom `Cache` wrapping our manager on Qwen2.5-0.5B; benchmark script; Colab T4 run | How production inference engines plug in | Token-for-token match with the baseline; results charts in `BENCHMARKS.md` |

After each phase you'll explain it back to me in your own words, as you would in an interview.

## Metrics and benchmarks

The headline result we want: correct output with a long context that doesn't fit in the GPU budget, at a speed close to the all-in-VRAM baseline.

| Metric | What it shows | Target |
| --- | --- | --- |
| Correctness | Generated tokens vs the no-offload baseline (greedy decoding) | 100% identical |
| Time per output token (ms) | Decode speed | Within about 10 to 20% of baseline with prefetch on |
| Stall time per token (ms) | Time the decode loop waits on a block | Close to 0 with prefetch on |
| GPU-tier hit rate (%) | How often a needed block is already on the GPU | As high as possible; compare LRU vs H2O |
| Peak GPU memory (MB) | Memory actually saved | Stays under the configured budget |
| Max context at a fixed GPU budget | The business win | Several times longer than without offloading |

Every benchmark is run three ways: everything on GPU, offload without prefetch, and offload with prefetch. The gap between the last two is the proof that the "no stall" design works.

One rule: offloading moves blocks, it never deletes them. The eviction policy only decides which blocks leave the GPU, so the output must stay exact.

## Write-ups

The write-ups are Markdown files in the repo, so GitHub renders them and recruiters see them next to the code.

| Write-up | When | What goes in it |
| --- | --- | --- |
| `docs/0N-<phase>.md` | End of each phase | The concept in plain words, one diagram, the key code, what surprised you, one interview Q&A |
| `DESIGN.md` | Start of phase 4, updated after | Architecture, block lifecycle, eviction and prefetch design, trade-offs considered |
| `BENCHMARKS.md` | Phase 6 | Setup (hardware, model, configs), results tables and charts, honest limits (simulated tiers, M1 unified memory) |
| `README.md` | Last | Problem in 3 lines, architecture diagram, headline numbers, how to run |
| Blog post (optional) | After shipping | "I built a KV-cache offloader to understand LLM memory", for LinkedIn or Medium |

Write each phase note on the day you finish the phase, while it's fresh. Those notes are your interview prep.

## Interview pitch and resume line

**30-second pitch (say it out loud):** "When an LLM generates text, it caches the keys and values of every past token. For long contexts that cache takes tens of gigabytes and fills the GPU. I built a memory manager that keeps only the hot cache blocks on the GPU and spills the rest to CPU RAM and SSD. A background prefetcher brings blocks back before the model needs them, so decoding doesn't stall. The output stays token-for-token identical, and one GPU can hold a much longer context."

**Resume line (numbers filled in after phase 6):** Built a hierarchical KV-cache offloader (GPU → CPU → NVMe) for LLM inference in PyTorch with paged blocks, attention-aware eviction and async prefetch; served X× longer context within a fixed GPU budget at Y% decode overhead on Qwen2.5-0.5B.

**Questions to be ready for:**

- Why cache K and V but not Q?
- What is PagedAttention, and what problem does it solve?
- How do you decide which blocks to evict? Why keep the first few tokens (attention sinks)?
- How did you hide transfer latency? What happens when a prefetch misses?
- What would change on a real H100 cluster (PCIe vs NVLink, GPUDirect Storage)?
