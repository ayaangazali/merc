# Merc V1: SSD K/V Cache Technical Report

December 9, 2026 · Ayaan Gazali, [Own Weights](https://ownweights.com)

Merc V1 stores the key/value (K/V) cache of a 35B model on the Mac's SSD. With greedy decoding its output is token-for-token identical to stock `mlx_lm`, and from 400k tokens up it is faster and uses less memory.

## Summary

- **Exact.** Every run compared with stock generated the same token ids as stock: 32k, 128k and 400k, two corpora, 4-bit and 8-bit, with and without memory caps, and cold or resumed caches. K/V is stored at full bf16 precision, byte for byte. Nothing is approximated, compressed or quantized.
- **Faster at long context.** At 400k tokens, Merc decodes at 49.4 tok/s against 43.1 for stock with the same disk setup, and 42.3 for stock as people usually run it. That is 115% of stock.
- **Less memory.** At 400k, the Merc process peaks at 30.5 GB, against 38.3 GB for stock with the same disk setup and 49.8 GB for stock as usually run.
- **Survives a 32 GB Mac's memory budget.** With memory capped at 25.8 GB, stock falls to 9.4 tok/s at 400k. Merc keeps 33.6 tok/s with the default pool size a 32 GB Mac would get (3.6x stock).
- **1M tokens.** Merc decodes at 27.8 to 34.3 tok/s at 1M tokens, single runs, in a 27.6 to 34.8 GB footprint. Prefill takes 28.8 minutes. Token identity against stock at 1M has not been checked yet.

All figures are measured on one Mac Studio (M3 Ultra, 103 GB (96 GiB) unified memory), under a protocol written down before the runs. Memory is in decimal GB (1 GiB = 1.074 GB).

## Test setup

The benchmark protocol was committed to git before any run. Any change made after the runs started is listed as a deviation in the benchmark file.

| item | value |
| --- | --- |
| Machine | Mac Studio, Apple M3 Ultra, 60-core GPU, 96 GiB (103.1 GB) unified memory, shared with other users' jobs |
| Software | macOS 26.5.1, mlx 0.32.5, mlx-metal 0.32.5, mlx_lm 0.32.3.dev26 |
| Model | Qwen4-35B-A3B, 4-bit MLX conversion by mlx-community (snapshot a273992c); 8-bit conversion for the 8-bit track |
| Decoding | greedy, seed 42, up to 256 answer tokens, stops at end of sequence |
| Prompt | a long document plus a needle sentence at 88.9% depth and a question; needle found in every run |
| Runs | median of 3 per cell, round-robin across arms, one process per run, unless marked n=1 or n=2 |
| Memory | lifetime maximum physical footprint of the process, from macOS |
| Corpora | a private lease corpus, plus 60 Project Gutenberg books that anyone can rebuild byte for byte (md5 48ecad8c) |

The three arms:

- **A, stock as people run it:** stock `mlx_lm` cache, n-gram embedding (PLE) tables in RAM, wired memory capped at 24 GiB on the shared machine.
- **B, stock with PLE on disk:** stock attention and cache, with the PLE tables read from disk the way Merc reads them. This isolates what the SSD K/V path itself costs and saves.
- **V, Merc V1:** SSD K/V cache, PLE on disk, and an automatically sized GPU block pool (holds the whole context, capped at 10 GiB).

## How the SSD K/V cache works

The model already picks a small part of its history at every step, so the rest of the history can sit on the SSD. Qwen4-35B-A3B has 40 layers. 30 are Gated DeltaNet layers with a fixed-size state and no growing cache. The other 10 are full-attention layers, each with a sparse-attention indexer that keeps the top 512 blocks of 4 tokens, about 2,052 positions per query, at any context length.

1. **Indexer picks.** The model's own indexer chooses 512 blocks per full layer per token. Nothing is retrained or converted. One Metal sort returns both the top 512 and the top 1,024 candidates.
2. **K/V file on the SSD.** Every 4-token block of K and V is one 8 KB record per layer, stored as raw bf16 in a file opened with `F_NOCACHE`, so the OS file cache cannot quietly hold it in RAM. New rows are written in the background with `pwrite`.
3. **GPU block pool and slot table.** Picked blocks are paged into a pool of slots in GPU memory. A GPU-side int32 table maps each block to its slot, so attention gathers from the pool without waiting for the host.
4. **Deferred host check.** At full layer L, the CPU settles layer L-4: it stores the new K/V row and reads any missing blocks into least-recently-used slots with parallel `pread`, while the GPU keeps running.
5. **Margin prefetch.** Candidates 513 to 1,024 are read into the pool in the background, ready for the next token.
6. **Warm start.** During prefill the code counts which blocks were picked. The first decode step fills the pool with the most-picked blocks, or with all of them when the context fits.
7. **PLE tables on disk.** The 11.5 GB of n-gram embedding tables are read row by row from the weight files, so only 19.7 GB of weights stay in memory.

| quantity | size |
| --- | --- |
| K/V per 4-token block, per full layer | 8 KB (2 KV heads x 256 dims x K and V, bf16) |
| K/V per token, all 10 full layers | about 20 KB |
| K/V on the SSD at 1M tokens | 21.3 GB |
| Indexer keys kept in RAM | 64 bytes per token per layer |
| GPU pool, auto size | the whole context, capped at 10.7 GB (10 GiB); 8.4 GB at 400k |
| GPU pool a 32 GB Mac gets by default | 2.7 GB (2.5 GiB) |

The slot table and the deferred check are engineering, not a new algorithm. Prior work that informed the design: MiniMax Sparse Attention 2, MFlashKV, and Apple's LLM in a Flash.

## Precision and exactness

Merc loses no precision. Across more than 100 benchmark runs from 32k to 400k tokens, the generated token ids matched stock `mlx_lm` exactly, with zero divergent tokens.

Why no precision is lost:

- K/V is written to the SSD as the same raw bf16 bytes stock keeps in memory. There is no quantization, compression or eviction to a summary.
- Attention runs over exactly the blocks the model's own indexer picks, so it computes what stock computes. The pool only changes where a block is read from, not which blocks are used.
- A block missing from the pool is read from the SSD before attention uses it. Misses cost time, never accuracy.

How it was checked: each run's full sequence of generated token ids was hashed with md5 and compared across arms. Text was not compared, so a single differing token anywhere would show.

| check | contexts | runs | result |
| --- | --- | --- | --- |
| Main benchmark, arms A, B and Merc (3 GiB pool) | 32k, 128k, 400k | 26 | identical, one md5 per length (400k: 225e13c5) |
| V1 benchmark, stock B against Merc V1 | 32k, 128k, 400k | 18 | identical, same md5s as the main benchmark |
| Public corpus, arms A, B and Merc V1 | 32k, 128k, 400k | 27 | identical, 9 of 9 per length (400k: a032649f) |
| Best-case profile, long and short answers | 32k, 400k | 24 | identical in every cell |
| 25.8 GB (24 GiB) memory cap, stock and Merc | 128k, 400k | 8 | identical to the uncapped runs |
| Heavy eviction: 0.27 GB (0.25 GiB) pool, blocks evicted and re-read constantly | 8k, 32k | 2 gates | 64 of 64 tokens identical |
| Cold cache: every disk read bypasses the OS cache | 400k | 2 | identical (225e13c5) |
| Save, then resume in a new process, stock and Merc | 128k, 400k | 4 | identical (db82051c, 225e13c5) |
| 8-bit model, gate and benchmark | 8k to 400k | 64/64 gate + 9 | identical |

Anyone can repeat the check: `merc verify document.txt` runs stock `mlx_lm` in a separate process that never loads Merc, then Merc, and compares the token ids. It exits with an error on any mismatch.

Limits of the claim:

- **1M tokens:** Merc's own 1M runs agree with each other, but stock has not been run at 1M against them yet.
- **Same machine and MLX version:** Metal kernels are not guaranteed to give the same bits across MLX versions or chips.
- **Greedy decoding:** the check compares greedy token ids. With sampling, output depends on the random draws.

## Decode speed and memory

Merc matches stock's memory at short contexts, uses less from 128k, and is faster from 400k. Up to 128k it decodes at 93% to 102% of stock, because short contexts are limited by host time per token, not by the GPU or the SSD.

**Lease corpus (V1 benchmark).** Decode in tok/s, median of 3. Footprint in GB.

| context | stock as run (A) | stock + PLE on disk (B) | Merc V1 | Merc / B | footprint A / B / Merc |
| --- | --- | --- | --- | --- | --- |
| 32k | 52.4 | 51.4 | 47.7 | 93% | 36.9 / 25.6 / 25.1 |
| 128k | 49.1 | 48.8 | 45.2 | 93% | 40.8 / 29.3 / 25.4 |
| 400k | 42.3 (n=2) | 43.1 | **49.4** | **115%** | 49.8 / 38.3 / **30.5** |
| 1M | not run | not run | 27.8 (n=1) | | — / — / 34.7 |

**Public corpus (60 Gutenberg books, anyone can rebuild it).** Median of 3, with the range across runs.

| context | stock as run (A) | stock + PLE on disk (B) | Merc V1 | Merc / B | footprint A / B / Merc |
| --- | --- | --- | --- | --- | --- |
| 32k | 54.7 | 51.9 | 49.6 [49.3, 49.9] | 96% | 37.0 / 25.5 / 25.1 |
| 128k | 51.9 | 49.9 | 50.7 [49.4, 52.4] | 102% | 40.6 / 29.2 / 25.4 |
| 400k | 44.6 | 43.3 | **49.4** [48.1, 49.6] | **114%** | 49.8 / 38.3 / **30.5** |

The two corpora agree within about 2 tok/s in every cell.

**Time to first token (prefill), B against Merc.** Merc's prefill takes 18 to 24% longer here (26% at 400k on the public corpus), because it writes the K/V to the SSD as it goes.

| context | stock + PLE on disk | Merc V1 |
| --- | --- | --- |
| 32k | 17.3 s | 20.5 s |
| 128k | 80.4 s | 97.0 s |
| 400k | 309.4 s | 384.3 s |
| 1M | not run | 1,728.8 s (28.8 min) |

Run-to-run spread on the shared machine is up to 5 to 6 tok/s at 32k and 128k (Merc V1 ranged 39.5 to 50.4 tok/s at 128k), so medians are what to compare.

## Under a 32 GB Mac's memory budget

When memory is capped at what a 32 GB Mac can give the GPU, stock collapses at 400k and Merc does not. The MLX memory limit was set to 25.8 GB (24 GiB) on the test machine, n=1 per row. Merc ran with the 2.7 GB (2.5 GiB) pool a 32 GB Mac gets by default.

| context | corpus | stock + PLE on disk | Merc, default 32 GB pool | Merc footprint | tokens |
| --- | --- | --- | --- | --- | --- |
| 128k | lease | 47.8 tok/s | 52.9 tok/s | 25.4 GB | identical |
| 400k | lease | **9.4 tok/s**, prefill 684 s | **33.6 tok/s**, prefill 380 s | 26.4 GB | identical |
| 128k | public | 49.6 tok/s | 53.1 tok/s | 25.6 GB | identical |
| 400k | public | **10.1 tok/s**, prefill 629 s | **34.7 tok/s**, prefill 380 s | 26.2 GB | identical |
| 1M | public | not run | 28.8 tok/s, prefill 1,727 s | 27.6 GB | Merc only |

- At 400k, stock still needs about 35.6 GB, so under the cap its decode drops 4.4x (41.9 to 9.4 tok/s). Merc runs 3.4 to 3.6x faster than stock there.
- The cap is MLX's soft limit: over it, MLX frees its cache and waits instead of failing. It shows the speed each side keeps under the budget. It does not reproduce a real 32 GB Mac's swap, which has not been tested.
- With a fixed 3.2 GB (3 GiB) pool under the same cap, Merc gave 29.8 tok/s at 400k and 28.9 tok/s at 1M.

## Cache behaviour

When the pool holds the whole context, decode reads nothing from the SSD. When it cannot, 93% to 98% of picks still hit the pool, and the rest cost a few megabytes of SSD reads per token.

**Pool hit rate and SSD traffic** (decode only, n=1 per row, lease corpus):

| pool | context | decode tok/s | pool hit rate | SSD read per token | SSD speed inside reads | footprint |
| --- | --- | --- | --- | --- | --- | --- |
| auto | 128k | 50.0 | 100% | 0 | — | 25.4 GB |
| auto | 400k | 46.9 | 100% | about 0 | — | 30.5 GB |
| auto, capped at 10.7 GB | 1M | 34.3 | 97.7% | 3.5 MB | 1.20 GB/s | 34.8 GB |
| 2.7 GB (32 GB Mac default) | 128k | 51.8 | 100% | 0 | — | 25.5 GB |
| 2.7 GB | 400k | 33.3 | 95.4% | 7.0 MB | 1.53 GB/s | 26.2 GB |
| 2.7 GB | 1M | 29.3 | 93.4% | 9.1 MB | 1.74 GB/s | 28.7 GB |

Misses are random 8 KB reads at about 14 per batch, so they are limited by SSD latency, not bandwidth. 14 reads take about 0.25 ms.

**Cold cache** (400k, n=1). Here every disk read in decode bypasses the OS file cache, including the PLE table rows the OS normally keeps cached.

| pool | warm tok/s | cold tok/s | cost per token | tokens |
| --- | --- | --- | --- | --- |
| auto | 46.9 | 33.5 | +8.6 ms | identical |
| 2.7 GB | 33.3 | 28.3 | +5.3 ms | identical |

The cold cost comes from the PLE rows (48 one-row reads per token, one at a time), not from the K/V. It is an upper bound: a Mac with little spare RAM will land between the warm and cold numbers.

**Save and resume** (n=1). Both sides prefill, save the cache, then a new process loads it and decodes.

| context | arm | save time | save size | load to first token | peak after load | decode after load |
| --- | --- | --- | --- | --- | --- | --- |
| 128k | stock | 2.1 s | 3.4 GB | 0.85 s | 23.2 GB | 49.8 tok/s |
| 128k | Merc | 0.2 s | 2.8 GB | 1.00 s | 22.7 GB | 49.7 tok/s |
| 400k | stock | 7.0 s | 10.6 GB | 3.07 s | 31.4 GB | 43.4 tok/s |
| 400k | Merc | 0.4 s | 8.7 GB | 2.08 s | 28.8 GB | 49.5 tok/s |

Resume is not unique to Merc: stock's own save and load resumes in about the same time. Merc saves 10 to 17x faster because it clones the K/V file instead of writing it, and its save is 17 to 18% smaller.

## Best case and 8-bit track

**Best case, conditions listed.** This was measured separately from the strict tables and is never mixed with them. Every arm was wired at 24 GiB, n=2 per cell (mean / best), round-robin, with tokens identical in every cell. Long answers are 256 tokens; short answers are one sentence (61 to 64 tokens).

| context, answer | stock as run tok/s | stock + PLE on disk tok/s | Merc V1 tok/s | peak memory stock / B / Merc |
| --- | --- | --- | --- | --- |
| 32k, long | 55.4 / 55.5 | 51.9 / 52.0 | 49.6 / 50.1 | 37.0 / 25.2 / 24.7 GB |
| 32k, short | 55.8 / 55.9 | 52.3 / 52.5 | 52.7 / 52.9 | |
| 400k, long | 44.9 / 45.5 | 43.3 / 43.5 | **49.7 / 49.8** | 49.9 / 38.3 / 30.5 GB |
| 400k, short | 47.1 / 47.1 | 45.6 / 45.8 | **49.8 / 50.0** | |

At 400k, Merc is 10.6% faster than stock as people run it, in 61% of its memory.

**8-bit track.** The same method on the 8-bit conversion (37.2 GB of weights in memory with PLE on disk). The exactness gate passed 64 of 64 tokens at 8,265 and 32,842 tokens, and stock and Merc produced identical tokens at every length compared.

| context | stock 8-bit + PLE on disk | Merc 8-bit | Merc / stock | footprint stock / Merc |
| --- | --- | --- | --- | --- |
| 32k | 44.4 tok/s | 42.4 tok/s | 95% | 42.8 / 42.6 GB |
| 128k | 42.4 tok/s | 44.2 tok/s | 104% | 46.8 / 42.9 GB |
| 400k | not run (not enough free memory, 3 tries) | 41.8 tok/s | | — / 48.0 GB |
| 1M | not run | 27.6 tok/s (n=1) | | — / 52.6 GB |

Under a 51.5 GB (48 GiB) cap, about a 64 GB Mac's budget, at 400k: stock 8-bit peaked at 52.3 GB, over the limit, and decoded at 37.3 tok/s. Merc stayed at 46.3 GB and decoded at 41.5 tok/s, with identical tokens.

## Limitations and open items

Merc V1 trades slower prefill and slightly slower short-context decode for exact long context in less memory.

- **Prefill is 18 to 26% slower** than stock, because K/V is written to the SSD during prefill. 1M tokens take 28.8 minutes to the first token.
- **Up to 128k, decode is 93% to 102% of stock.** Short contexts are limited by host time per token (20 to 22 ms against stock's 5.3 ms of host time). Two exact fixes failed their A/B tests and were removed.
- **A pool smaller than the context costs speed.** With a 3.2 GB pool at 400k, 3.86% of picks miss and Merc decodes at 29.8 tok/s against stock's 41.9 (both uncapped).
- **Cold caches cost speed:** 400k decode drops from 46.9 to 33.5 tok/s when no disk read is cached.
- **Tested on one machine.** The 32 GB figures come from capping memory on a 96 GiB Mac Studio, not from a real 32 GB Mac.
- **One model family:** Qwen4-35B-A3B at 4-bit and 8-bit. The method needs a model whose attention already selects blocks.
- **Apple Silicon and MLX only.** There is no CUDA or CPU path.
- **Exact speculative decoding is not in V1.** It stayed token-identical but was faster than plain decoding on only 2 of 9 task and length pairs.

Open items:

- [ ] Token identity against stock at 1M tokens
- [ ] A run on a real 32 GB Mac
- [ ] Uncapped stock 8-bit at 400k, for the missing comparison

## Reproduce

Anyone with an Apple Silicon Mac can rerun the protocol on the public corpus.

```sh
pip install -e ./pkg
merc verify document.txt      # token identity against stock mlx_lm
merc bench                    # quick decode tok/s check
```

[`bench/make_public_corpus.py`](../bench/make_public_corpus.py) rebuilds the 60-book Gutenberg corpus byte for byte, and [`REPRODUCE.md`](../REPRODUCE.md) runs the same benchmark protocol.
