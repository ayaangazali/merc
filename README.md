# Merc

Exact long-context Qwen4 on Apple Silicon, with the K/V cache on the SSD. Now also on NVIDIA GPUs through MLX's CUDA backend (experimental).

Qwen4-35B-A3B already decides, at every step, which small part of its history it needs: its sparse attention indexer keeps 512 blocks of 4 tokens per full-attention layer, whatever the context length.[^arch] Merc takes that literally. The full key/value history goes to a file on the SSD, and only the picked blocks are paged into a GPU block pool. The n-gram embedding (PLE) tables are read from disk too. On the same weights, greedy output is token-for-token identical to stock `mlx_lm` at every length compared with stock (32k, 128k, 400k).[^v1f]

At 400k tokens, Merc V1 decodes at 49.4 tok/s in a 30.5 GB process. Stock with its PLE tables on disk decodes at 43.1 tok/s in 38.3 GB, and stock as people usually run it at 42.3 tok/s in 49.9 GB.[^v1f][^bm400] Under a 25.8 GB (24 GiB) memory cap, about the GPU working set of a 32 GB Mac, stock falls to 9.4 tok/s at 400k while Merc with a small pool keeps 29.8 tok/s.[^cap]

This is Version 1, the exact mode. There is no lossy option in it: no approximate attention, no compressed K/V, no low-bit experts.[^rules]

## Links

- **Launch video (81 s):** plays at the top of the [Hugging Face page](https://huggingface.co/ayaangazali/merc)
- **Hugging Face:** [huggingface.co/ayaangazali/merc](https://huggingface.co/ayaangazali/merc)
- **Technical report:** [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md): every number, the exactness checks, pool hit rates, SSD reads per token, cold cache, save and resume, the 8-bit track
- **Reproduce the benchmark:** [REPRODUCE.md](REPRODUCE.md)
- **Own Weights:** [ownweights.com](https://ownweights.com)
- **Author:** Ayaan Gazali, [X](https://x.com/ayaangazali) and [LinkedIn](https://www.linkedin.com/in/ayaangazali)

## Headline numbers

Mac Studio M3 Ultra (96 GiB), mlx-community/Qwen4-35B-A3B-4bit-text, greedy decoding of up to 256 tokens. Each cell is the median of 3 runs, one process per run, unless marked. Footprint is the lifetime maximum physical footprint of the process. Prose gives decimal GB (1 GiB = 1.074 GB); tables give GiB as measured. "32 GB Mac" is Apple's product name.

| context | stock mlx_lm tok/s | stock footprint | stock + PLE on disk tok/s | stock + PLE on disk footprint | Merc V1 tok/s | Merc V1 footprint | Merc / stock + PLE on disk |
|---|---|---|---|---|---|---|---|
| 32k | 52.4 | 34.4 GiB | 51.4 | 23.8 GiB | 47.7 | 23.4 GiB | 93% |
| 128k | 49.1 | 38.0 GiB | 48.8 | 27.3 GiB | 45.2 | 23.7 GiB | 93% |
| 400k | 42.3 (n=2) | 46.4 GiB | 43.1 | 35.7 GiB | **49.4** | 28.4 GiB | **115%** |
| 1M | not run | | not run | | 27.8 (n=1) | 32.4 GiB | |

Sources: "stock + PLE on disk" and Merc V1 from the V1 benchmark (BENCHMARK.md amendment 1)[^v1f]; "stock mlx_lm" from the main benchmark run, same protocol, same stock code.[^bm32][^bm128][^bm400]

- "stock mlx_lm" is stock as people run it (PLE tables in RAM), except the wired limit is capped at 24 GiB on the shared test machine. `mlx_lm generate` on its own wires up to Metal's recommended working set.[^bmarm]
- "stock + PLE on disk" is stock attention and cache with the PLE tables read from disk the way Merc reads them. It isolates what the SSD K/V path itself costs and saves.
- Merc V1 runs with `--pool-gib auto`: the pool holds the whole context, capped at 10 GiB. At 400k that is a 7.8 GiB pool with no misses, and every Merc run beat every stock run.[^v1f][^v11]
- Time to first token, stock + PLE on disk against Merc: 17.3 against 20.5 s at 32k, 80.4 against 97.0 s at 128k, 309.4 against 384.3 s at 400k. Merc at 1M: 1,728.8 s (28.8 minutes).[^v1f]
- At 1M the pool is capped at 10 GiB (39% of the context), so some picks miss and wait on the SSD.[^v1f] In a separate stock run at 1M, stock decoded at 31.6 tok/s with a 56.1 GB footprint.[^s1m]

`REPRODUCE.md` runs the same protocol on your Mac.

### Public corpus (anyone can rebuild it)

The tables above use a private lease corpus. This rerun uses 60 Project Gutenberg books that `bench/make_public_corpus.py` rebuilds byte for byte (corpus md5 48ecad8c9be37ae47a4e4fc51ea867d5). The protocol is the same strict one (median of 3, round-robin), and all three arms produced identical tokens at every length.[^e11]

| context | stock mlx_lm tok/s | stock footprint | stock + PLE on disk tok/s | stock + PLE on disk footprint | Merc V1 tok/s | Merc V1 footprint | Merc / stock + PLE on disk |
|---|---|---|---|---|---|---|---|
| 32k | 54.7 | 34.5 GiB | 51.9 | 23.7 GiB | 49.6 | 23.3 GiB | 96% |
| 128k | 51.9 | 37.8 GiB | 49.9 | 27.2 GiB | 50.7 | 23.6 GiB | 102% |
| 400k | 44.6 | 46.4 GiB | 43.3 | 35.6 GiB | **49.4** | 28.4 GiB | **114%** |

Under a 24 GiB memory limit, with the 2.5 GiB pool a 32 GB Mac gets by default (n=1), on the same corpus: 53.1 tok/s at 128k against stock's 49.6, and 34.7 tok/s at 400k against stock's 10.1 (3.4x). At 1M, Merc decodes at 28.8 tok/s with a 25.7 GiB footprint; stock was not run at 1M.[^e11]

### Best case (conditions listed)

The table above is the typical case (strict protocol). This one is the best legitimate case, measured separately and never mixed with it.
- Conditions: every arm wired at 24 GiB; ours with the V1 auto pool; n=2 per cell (mean / best); round-robin; token-identical in every cell.
- Long answers are 256 tokens. Short answers are one sentence (61-64 tokens).[^opt]

| context, answer | stock mlx_lm (PLE in RAM) tok/s | stock + PLE on disk tok/s | Merc V1 tok/s | peak memory stock / + PLE on disk / Merc |
|---|---|---|---|---|
| 32k, long | 55.4 / 55.5 | 51.9 / 52.0 | 49.6 / 50.1 | 34.5 / 23.5 / 23.0 GiB |
| 32k, short | 55.8 / 55.9 | 52.3 / 52.5 | 52.7 / 52.9 | |
| 400k, long | 44.9 / 45.5 | 43.3 / 43.5 | **49.7 / 49.8** | 46.5 / 35.7 / 28.4 GiB |
| 400k, short | 47.1 / 47.1 | 45.6 / 45.8 | **49.8 / 50.0** | |

With the pool a 32 GB Mac would get by default (2.5 GiB) and a 24 GiB memory limit: 52.9 tok/s at 128k and 33.6 tok/s at 400k, where stock under the same limit runs at 47.8 and 9.4.[^cap25]

### Under a 24 GiB memory cap

MLX memory limit set to 24 GiB, n = 1 per row, Merc with a fixed 3 GiB pool (`--pool-gib 3`, the setting of the main benchmark). The limit is soft: over it, MLX frees its cache and waits on queued work instead of failing. So this shows the speed each side keeps under the cap. It does not emulate a 32 GB Mac's swap.[^capproto]

| context | stock + PLE on disk tok/s | stock footprint | Merc tok/s | Merc footprint |
|---|---|---|---|---|
| 128k | 47.8 | 25.0 GiB | 48.5 | 23.7 GiB |
| 400k | **9.4** | 33.2 GiB | **29.8** | 24.4 GiB |
| 1M | not run | | 28.9 | 25.7 GiB |

At 400k, stock still needs 35.6 GB. Its decode drops from 41.9 to 9.4 tok/s (4.4x slower) and its time to first token goes from 312 to 684 s. Merc stays at 26.2 GB and runs at the same 29.8 tok/s as uncapped.[^cap] At 1M it decodes at 28.9 tok/s at a 27.6 GB footprint; stock was not run at 1M in this benchmark (it needed 64 GB free and the machine had 61).[^cap1m]

### V1 status

| item | status |
|---|---|
| automatic pool sizing | done: `--pool-gib auto` holds the whole context up to 10 GiB (LTX-V1-1)[^v11] |
| closing the short-context gap | not closed: 93% of stock at 32k and 128k; ours is host-bound there, and two exact fixes failed their A/Bs (LTX-V1-2)[^v12] |
| exact speculative decoding | not in V1 (faster on only 1, 0 and 1 of 3 tasks, LTX-V1-3)[^v13]; now shipped as opt-in `--turbo` with a batched exact check, see Merc Turbo below |
| 1M: token identity against stock | pending |
| a run on a real 32 GB Mac | pending |

## Merc Lite: 16 and 24 GB Macs

`--mac-gb 16` or `--mac-gb 24` runs the same 35B model on a Mac with 16 or 24 GB of memory. Only some of the mixture-of-experts weights stay in memory (64 of 256 experts per layer in 16 GB mode); the rest are read from a 17 GB expert file on the SSD, built once on the first run. The K/V cache stays on the SSD as in V1. Greedy output is token-for-token identical to stock `mlx_lm` run with the same prefill step.[^lite]

| Mac | mode | 32k tok/s | 128k tok/s | 400k tok/s | max footprint | time to first token (32k / 128k / 400k) |
|---|---|---|---|---|---|---|
| Mac mini M4, 16 GB (real) | `--mac-gb 16` | 9.33 | 7.43 | 7.73 | 8.8 / 9.2 / 10.2 GiB | 178 / 773 / 3,109 s |
| Mac Studio M3 Ultra | `--mac-gb 24` | 27.4 | 24.7 | 18.6 | 17.1-17.5 GiB | |

n = 1 per cell on the Mac mini; 24 GB mode is the median of 3. The Mac mini runs had no browser or other apps open (Terminal and background services only), and swap never grew.[^lite]

- 16 GB mode uses a 12 GiB MLX budget and a prefill step of at most 4096 (an earlier 48-expert setting ran at 7.57 / 6.37 / 6.70 tok/s under 9.2 GiB; 80 experts swapped at 400k); 24 GB mode an 18 GiB budget. `merc verify --mac-gb 16` compares against stock at the same prefill step, because a different chunking changes stock's own rounding.
- Exactness: identical to stock over 256 tokens at 8k, 32k and 128k in both modes. The current 64-expert setting gives the same text as the verified 48-expert setting at 32k, 128k and 400k on the Mac mini (the number of experts kept in memory changes what is read from the SSD, not the arithmetic).[^lite]
- 16 GB mode is tested up to 400k; 1M went over budget with the earlier, smaller setting, so it is not claimed.
- Reading the prompt is slow on the Mac mini: 13 minutes at 128k and 52 minutes at 400k.
- 24 GB mode has not been run on a real 24 GB Mac; its numbers come from the Studio under an 18 GiB cap.

```sh
python -m merc_mlx.generate long_document.txt --mac-gb 16 --kv-dir /path/on/ssd
```

## Merc Turbo: faster decode, same tokens

`--turbo` adds exact speculative decoding: Qwen's multi-token-prediction head drafts 2 tokens, and one batched pass of the model checks them. The batched check is built to give the same bits as one-token steps (4-bit layers batched with stride-0 broadcast weights, the small float router layers one row at a time, recurrent layers and attention stepped per token), so the output is token-for-token identical to stock `mlx_lm`.[^turbo]

Decode tok/s, Mac Studio M3 Ultra, 4-bit model, lease corpus, 256 tokens, median of 3 runs; plain Merc is the median of 6 runs that bracket each Turbo run.

| context | task | plain | `--turbo` | change |
|---|---|---|---|---|
| 32k | quote a clause | 45.2 | 55.4 | +23% |
| 32k | summarise | 43.1 | 51.6 | +20% |
| 32k | list rent figures | 43.7 | 61.4 | +40% |
| 128k | quote a clause | 51.6 | 54.6 | +6% |
| 128k | summarise | 50.4 | 46.3 | -8% |
| 128k | list rent figures | 50.6 | 57.8 | +14% |
| 400k | quote a clause | 48.3 | 59.8 | +24% |
| 400k | summarise | 48.2 | 42.8 | -11% |
| 400k | list rent figures | 48.2 | 52.7 | +9% |

Every Turbo run produced the same tokens as plain decoding.[^turbo]

### Fused exact decode (on by default)

Both plain Merc and `--turbo` now run selected layers through MLX's `mx.compile` fusion (GatedResidual, the recurrent delta update, the MoE block, norms and the exact verify), each fused kernel checked bit-identical to the unfused one before it was kept.[^fused] Nothing else changes: same cache, same tokens, `merc verify` identical with and without `--turbo`.

Package A/B on the same machine, one process per run, 256 decode tokens, public prompts:

| context | plain A → B | `--turbo` A → B |
|---|---|---|
| 32k | 50.9 → 52.5 tok/s | 51.0 → 57.8 tok/s |
| 128k | 50.3 → 52.1 tok/s | 44.4 → 49.4 tok/s |
| 400k | 48.6 → 50.0 tok/s | 40.9 → 45.5 tok/s |

The fastest exact decode measured with it is **78.8 tok/s** (Turbo, extraction-style prompt, 32k context), against stock `mlx_lm`'s 52.2.[^fused]

- Turbo is opt-in. It wins when the answer copies from the document (quotes, figures, extraction), where the draft head guesses right 73-95% of the time. It loses on open-ended answers at 128k and beyond, where it guesses right about 57% of the time. On the public corpus prompt ("who are the main characters"): +9% at 32k, -9% at 128k and -8% at 400k.
- It reads the prompt 2,048 tokens at a time to keep the draft head's memory down, so time to first token is 11-27% longer (400k: 486 against 383 s). Footprint: 23.6 / 24.7 / 30.3 GiB at 32k / 128k / 400k, against 23.2 / 23.6 / 28.3 GiB without it.
- The draft head (484 MB, Qwen's MTP weights converted to 4-bit MLX) downloads from Hugging Face on first use. Turbo needs a 32 GB or larger Mac and cannot be combined with `--mac-gb 16/24`; `merc chat` does not support it yet.
- `merc verify document.txt --turbo` checks it on your own document.

```sh
python -m merc_mlx.generate long_document.txt --turbo --kv-dir /path/on/ssd
```

## Exactness

The claim: with greedy decoding, Merc produces the same token ids as stock `mlx_lm` on the same weights, at every length compared with stock (32k, 128k, 400k).

What has been checked:

- Main benchmark: at 32k, 128k and 400k, every run of every arm (stock, stock + PLE on disk, Merc with a 3 GiB pool) generated the same token sequence, one md5 per length, 26 runs in all.[^bm32][^bm128][^bm400] The capped 128k and 400k runs produced the same tokens as the uncapped ones.[^cap]
- V1 benchmark: all 18 runs of stock + PLE on disk and Merc V1 at 32k, 128k and 400k have the same md5 as the main benchmark at each length. The Merc V1 run at 1M has the same md5 as the earlier Merc run at 1M.[^v1f]
- Heavy eviction: on the real model, 64 of 64 tokens identical at 8k and 32k with a 3 GiB pool and with a 0.25 GiB pool, where blocks are evicted and re-read all the time.[^exact]
- Tiny-model tests on CPU and Metal with forced eviction, including the fixes for a stale flag after a second prefill, a gather before a pending row was settled, and dropped background write errors.[^fixes]
- 1M: token identity against stock pending. Stock was not run at 1M in the benchmark.[^cap1m]

How to check it yourself: `merc verify` (or `python -m merc_mlx.verify`) runs the same prompt through stock `mlx_lm` in a separate process that never imports `merc_mlx`, then through Merc, with greedy decoding, and compares the generated token ids.

```sh
python -m merc_mlx.verify doc.txt --max-tokens 256
```

It prints one JSON line with `identical` and `first_divergence`, and exits 1 on a mismatch. Both runs use the same chat template (thinking off), prefill step and PLE setting.

The benchmark compares the full generated token-id sequences, not text, so a single differing token anywhere would show.[^ids] Exactness here means bit-identical greedy output on the same machine and the same MLX version; Metal kernels are not guaranteed to give the same bits across MLX versions or chips.

## How it works

Qwen4-35B-A3B has 40 layers. 30 are Gated DeltaNet layers with a fixed-size state, so they have no growing cache. The other 10 are full-attention layers, and each has Qwen's own sparse attention: a small indexer averages keys over blocks of 4 tokens, scores every block against the current query and keeps the top 512 blocks plus the open one, about 2,052 positions per query.[^arch] The full history is about 20 KB per token over the 10 layers (21.3 GB at 1M), but each step reads only the picked blocks. So the history can live on the SSD.[^arch]

```
            prefill (chunks of 8,192 tokens)
                       |
                       v
   +-------------------------------------------+
   | K/V file on SSD, one 8 KB record per      |
   | 4-token block per full layer (F_NOCACHE)  |
   +-------------------------------------------+
        ^ pwrite new rows     | pread missing blocks
        |                     v
   +-------------------------------------------+
   | GPU block pool (auto: up to 10 GiB)       |
   | slot table: block -> pool slot (int32)    |
   +-------------------------------------------+
                       ^
                       | gather pool[slot_table[block]]
   +-------------------------------------------+
   | full layer L: indexer picks top 512       |
   | blocks (+ 1,024 candidates for prefetch)  |
   | sparse attention over the picked blocks   |
   +-------------------------------------------+
                       |
   host, while the GPU runs L -> L+4:
   resolve layer L-4: store its new row,
   read its missing blocks, prefetch margin
```

1. **Indexer picks.** Qwen4's own indexer chooses 512 blocks of 4 tokens per full layer per token. Nothing is retrained or converted. At decode, one Metal sort gives both the top 512 and the wider margin list.[^sort]
2. **K/V file on SSD.** Every block of K and V is one 8 KB record per layer in a file opened with `F_NOCACHE`, so the OS file cache cannot quietly hold it in RAM. New rows are written in the background with `pwrite`.[^decode]
3. **GPU block pool with a slot table.** The pool is an MLX array of block slots. By default it is sized to hold the whole context, capped at 10 GiB and by the Mac's GPU memory budget (7.8 GiB at 400k, 102,400 blocks per layer).[^v11] An int32 slot table on the GPU maps each block to its slot, so attention gathers from the pool without waiting for the host. The decode graph can be built before the host knows which blocks are resident.[^decode]
4. **Deferred host check, one full layer behind.** At full layer L, the host settles layer L-4: it stores that token's new K/V row and reads any missing blocks with parallel `pread` into least-recently-used slots. Then it submits the GPU work up to layer L's block choice. The CPU prepares the next segment while the GPU runs the current one.[^decode]
5. **Margin prefetch.** The indexer also returns the top 1,024 candidates. After each check, the ones beyond the top 512 are read into the pool in the background for that layer's next token.[^margin]
6. **Pool fill from prefill.** During prefill, the code counts which blocks each chunk picked, with decay. At the first decode step the pool is filled with the most-picked blocks, or with every block when the whole context fits, so decode starts warm.[^decode]
7. **PLE on disk.** The 11.5 GB of n-gram embedding tables are read row by row from the safetensors files instead of being loaded, so the weights held in memory drop to 19.7 GB.[^ple]

Prefill uses dense attention over the history for each 8,192-token chunk. A prefetch of the next full layer's history exists in the code but is off by default and was off in every measured run. The indexer keeps one 128-dim key per block in RAM (64 B per token per layer). The indexer's top-k runs in chunks, which cut the 1M prefill peak from 33.6 to 25.9 GB.[^prefill]

## Install

### Install in one line

Paste this into Terminal on an Apple Silicon Mac with 32 GB of memory or more and macOS 14 or later:

```sh
curl -fsSL https://raw.githubusercontent.com/ayaangazali/merc/main/install.sh | bash
```


It checks the Mac (Apple Silicon, macOS version, memory, the Xcode Command Line Tools, free disk space), installs [uv](https://docs.astral.sh/uv/) if it is missing, builds an isolated Python environment in `~/.merc` with the pinned MLX versions, downloads `mlx-community/Qwen4-35B-A3B-4bit-text` (about 31 GB) into `~/.merc/hf`, puts a `merc` command in `~/.local/bin`, and starts a chat. It never uses `sudo` and is safe to run again; a re-run updates the package and resumes an interrupted download. Keep free SSD space for the K/V file on top of the model: about 20 KB per token of context, 21.3 GB at 1M tokens.

Options: `bash -s -- --no-model` installs the software only (no download, no chat); `MERC_HOME=/path` installs somewhere other than `~/.merc`.

```sh
merc chat [document.txt]       # multi-turn chat; a document opens the first turn
merc verify document.txt       # token identity against stock mlx_lm
merc bench                     # quick decode tok/s check
merc doctor                    # environment, free memory, GPU wired limit, disk space
```

`merc chat` keeps one SSD K/V cache for the whole session, so each turn prefills only its own new tokens, never the history. `--max-context` (default 1,048,576) caps the session length and `--max-tokens` (default 2048) caps each reply.

Uninstall:

```sh
rm -rf ~/.merc ~/.local/bin/merc
```

### Install from source

Requirements: a Mac with Apple Silicon, Python 3, the Xcode Command Line Tools (a small C reader for missing blocks is compiled on first use[^cread]), and free SSD space for the K/V file, about 20 KB per token of context (21.3 GB at 1M).[^arch]

Tested with macOS 26.5.1, mlx 0.32.5, mlx-metal 0.32.5 and mlx_lm 0.32.3.dev26+g3c5fda5c2.[^hw]

```sh
git clone https://github.com/ayaangazali/merc.git
cd merc
pip install -e ./pkg
```

The package ships `ssdkv.py`, `ple_disk.py` and `rd.c` copied from research commit 2342a04, the V1 final code the V1 benchmark ran (its decode path is unchanged from the benchmarked code), plus `fused.py`, the fused exact decode path below; `merc_mlx._source.SOURCE_COMMIT` records the research commit.[^v1f]

The model is `mlx-community/Qwen4-35B-A3B-4bit-text`. The benchmark used snapshot `a273992c21ffb7ce7fdfd67c360a6497d5bb364f`.[^hw]

### NVIDIA GPUs (Linux, experimental)

Merc runs on NVIDIA GPUs through MLX's CUDA backend, with the same code and the same exactness check. On Linux the package pulls `mlx[cuda13]` instead of `mlx-metal`:

```sh
python3 -m venv ~/.merc-cuda
~/.merc-cuda/bin/pip install "merc-mlx @ git+https://github.com/ayaangazali/merc.git#subdirectory=pkg"
~/.merc-cuda/bin/merc verify document.txt --model mlx-community/Qwen4-35B-A3B-4bit-text
```

Requirements: an NVIDIA GPU with a CUDA 13 driver, Python 3.10+, `cc` with OpenMP (the missing-block reader is compiled on first use), and SSD space for the K/V file. Tested on one machine: NVIDIA GB10 (DGX Spark, aarch64, Ubuntu 24.04, driver 580.178.04), mlx 0.32.5 with mlx-cuda-13 0.32.5. x86_64 and discrete RTX cards are untested.

Measured on the GB10, public corpus, decode 256 tokens, one run per row:

| context | stock tok/s | Merc tok/s | stock peak | Merc peak | same tokens |
|---|---|---|---|---|---|
| 32k | 32.9 | 32.6 | 23.0 GB | 22.3 GB | yes |
| 128k | 30.7 | 21.9 (1 GiB pool, see below) | 25.5 GB | 22.5 GB | yes |

`merc verify` is also token-identical on two lease documents (8k: 163 of 163 tokens; 32k: 256 of 256).

What is different on CUDA:
- Prefill uses 1,024-token chunks. MLX's CUDA backend fails on larger prefill chunks of this model with `cuGraphAddKernelNode ... invalid argument`, for stock `mlx_lm` as well.
- Two changes keep the output identical to stock: prefill follows stock's rule for when to use sparse attention (stock falls back to masked dense attention below a minimum context when the fused kernel is not available), and unused slots in the gathered K/V blocks are zeroed before attention, because CUDA attention is not blind to them as Metal's is.
- K/V reads go through the Linux page cache (there is no `F_NOCACHE` here).
- The 128k Merc row ran with a 1 GiB K/V pool: `--pool-gib auto` read a memory field that only Macs report. That is fixed (on CUDA it now uses the GPU's free memory); the rerun is pending.
- The GB10 has 128 GB of unified memory, so these runs show exactness and speed, not the memory limit. The memory saving matters most on cards with 16 to 24 GB of VRAM, which we have not tested yet.

## Usage

```sh
python -m merc_mlx.generate long_document.txt \
  --model mlx-community/Qwen4-35B-A3B-4bit-text \
  --max-tokens 256 \
  --kv-dir /path/on/ssd
```

The prompt file is the first argument; without it the prompt is read from stdin. `python -m merc_mlx.generate --help` lists every option. A Hugging Face id is downloaded to a local snapshot first (the default model at the benchmarked revision), because the PLE tables are read from the `.safetensors` files.

The defaults are the V1 settings: `--pool-gib auto`, PLE tables on disk, prefill step 8192 (the 1M runs used 4096), margin 2 and the history prefetch off.[^v1f] `--pool-gib auto` sizes the pool to hold the whole context, capped at 10 GiB and at the Mac's GPU working-set budget minus 21.5 GiB for the weights (at least 1 GiB). On the 96 GiB test Mac only the 10 GiB cap applied; the lower cap a 32 GB Mac gets has not been benchmarked on one. `--pool-gib 3` is the setting of the main benchmark and the 24 GiB cap rows.[^bmarm] `--no-ple-disk` loads the 11.5 GB of PLE tables into RAM instead, so the footprint grows by about that much (stock against stock + PLE on disk at 32k: 37.0 against 25.4 GB).[^bm32] The K/V file goes in `--kv-dir`; put it on the internal SSD.

## Limitations

- **Prefill takes 18 to 24% longer than stock** (32k: 20.5 against 17.3 s; 128k: 97.0 against 80.4 s; 400k: 384.3 against 309.4 s), because K/V is written to the SSD as prefill runs. 1M takes 28.8 minutes to the first token.[^v1f]
- **Up to 128k it decodes at 93% of stock** (32k: 47.7 against 51.4 tok/s; 128k: 45.2 against 48.8). At short contexts Merc is bound by host time per token, not by the GPU or the SSD.[^v1f][^v12]
- **When the pool cannot hold the context, 400k is slower than stock.** With a 3 GiB pool, 29.8 against 41.9 tok/s, because 3.86% of picks miss the pool and wait on the SSD.[^bm400] Macs whose GPU budget caps the auto pool below the context size are in that regime; it has not been measured on one. At 1M the 10 GiB cap leaves misses too: 27.8 tok/s at a 34.7 GB footprint.[^v1f]
- **Cold caches cost speed.** The n-gram tables and the K/V misses are read from disk. On the test machine the OS keeps the tables cached. With every decode read uncached, 400k decode drops from 46.9 to 33.5 tok/s with the auto pool, and from 33.3 to 28.3 tok/s with the 2.5 GiB pool a 32 GB Mac gets. A Mac with little spare RAM will sit between those numbers.[^e9]
- **MLX only.** Apple Silicon (Metal), or NVIDIA GPUs through MLX's CUDA backend (experimental, tested on one GB10). There is no CPU path.
- **Tested on one machine:** a single Mac Studio M3 Ultra with 96 GiB. The 32 GB figures come from capping MLX memory at 24 GiB on that machine, not from a real 32 GB Mac, whose SSD and swap behaviour may differ.[^capproto][^hw]
- **One model:** Qwen4-35B-A3B 4-bit. The method needs a model whose attention already selects blocks.
- Speeds vary between separate runs on the shared test machine: Merc V1 ranged 39.5 to 50.4 tok/s at 128k.[^v1f][^spread]

## Prior art and credits

- **Qwen** for Qwen4-35B-A3B and its sparse attention indexer. The weights are Qwen's, released under Apache 2.0; this repository ships no weights. **mlx-community** for the 4-bit MLX conversion Merc runs.
- **MLX** and **mlx-lm** from Apple, which Merc patches and is checked against.
- **MSA2** (MiniMax Sparse Attention 2, arXiv 2612.07395): block-sparse attention where only selected blocks are read, so the cache can sit off the GPU. Here that half is Qwen4's native indexer, unchanged.[^prior]
- **MFlashKV** (arXiv 2612.09588): model and storage co-design that serves sparse attention from flash. Here that half is our own implementation for unified memory on macOS, written from scratch, not their code.[^prior]
- **LLM in a Flash** (Alizadeh et al., Apple, arXiv 2312.11514): running models larger than memory by reading from flash on demand, the SSD lineage this work follows. It pages weights; Merc pages the K/V cache.
- Related systems that keep sparse-attention K/V on host memory or SSD on server GPUs and PCs: SolidAttention, PulseInfer, HiSparse, AVSG, IndexServe.[^prior]

The slot table and the deferred check are engineering, not a new algorithm. The claim is the measured result, with exactness checked.[^prior]

## License

MIT for the code in this repository (see `LICENSE`). The model is not part of this repository: Qwen4-35B-A3B is released by Qwen under Apache 2.0, and the 4-bit conversion is mlx-community's.

## Sources

[^turbo]: EXPERIMENTS.md LTX-N4 and LTX-N5 (2026-12-10): `bexact_logits.py` max logit difference 0.0 at S = 2, 4, 7, 11, 16; `test_spec.py` PASS on Metal and CPU; `spec_check` 64/64 on the Merc cache; `spec_speed.py` k2 runs and bracketing base runs, 3 runs per length; package `merc verify --turbo` identical at 7,801 / 30,973 / 131,044 tokens and on the public 32k prompt.
[^lite]: EXPERIMENTS.md LTX-N1, LTX-N2, LTX-N3 and LTX-N7 (2026-12-10): Lite verify at 7,801 / 30,973 / 131,044 tokens for both modes; Mac mini M4 16 GB runs under a memory guard; Studio runs on the Gutenberg public corpus.
[^opt]: research/longctx_mac/BENCHMARK.md, "Optimistic profile results" (amendment 2 as trimmed); EXPERIMENTS.md LTX-E7.
[^cap25]: research/longctx_mac/BENCHMARK.md, amendment 4 results; EXPERIMENTS.md LTX-E10. Stock under the cap: LTX-E6.

Every number above comes from `research/longctx_mac/BENCHMARK.md` (pre-registered benchmark run on commit 27c50d3, and its amendment 1, the V1 benchmark run on V1's code) or an `EXPERIMENTS.md` entry, in the research repository. GB figures in prose are those GiB values times 1.074.

[^v1f]: BENCHMARK.md, "Amendment 1 results", and EXPERIMENTS.md LTX-V1-F: arm B (stock, PLE on disk) and arm V (V1, `--pool-gib auto`), medians of 3 at 32k / 128k / 400k: B 51.35 / 48.81 / 43.08 tok/s, V 47.74 [46.44, 50.30] / 45.16 [39.53, 50.40] / 49.35 [47.87, 49.84]; TTFT B 17.3 / 80.4 / 309.4 s, V 20.5 / 97.0 / 384.3 s; footprint B 23.80 / 27.25 / 35.69 GiB, V 23.37 / 23.67 / 28.43 GiB; 1M V n=1: 27.82 tok/s, TTFT 1,728.8 s, footprint 32.35 GiB; every md5 equal to the main benchmark (LTX-E6) at its length; pool 7.8 GiB at 400k, capped at 10 GiB (39% of the context) at 1M; code at 0d6c765, decode path unchanged in 2342a04.
[^v11]: EXPERIMENTS.md LTX-V1-1: `pool_gib="auto"` sizes the pool to the whole context (`max_tokens / 4` blocks per layer), capped at `AUTO_CAP_GIB` = 10 GiB; 102,400 blocks per layer and 7.8 GiB at 400k; miss rate 3.9% to 0. The lower cap from the GPU budget is in `merc_mlx/generate.py`, `pool()`.
[^v12]: EXPERIMENTS.md LTX-V1-2: at 32k ours spends 20-22 ms of host time per 21.5-22.5 ms token against stock's 5.3 per 19.5; LEAN and the resident fast path failed their counterbalanced A/Bs and were removed.
[^v13]: EXPERIMENTS.md LTX-V1-3: exact MTP speculative decoding, all 45 runs token-identical, best k beat both base runs on 1/3, 0/3, 1/3 tasks; killed for V1.
[^bm32]: BENCHMARK.md, Results, "32k (32,628 tokens)": arms A, B, C decode tok/s, TTFT and max footprint medians; one md5 over all 9 runs.
[^bm128]: BENCHMARK.md, Results, "128k (130,931 tokens)": arms A, B, C medians; C range 43.30 to 50.58; one md5 over all 9 runs.
[^bm400]: BENCHMARK.md, Results, "400k (409,460 tokens)": arms A (n=2), B, C medians; C miss rate 3.86%; one md5 over all 8 runs.
[^cap]: BENCHMARK.md, Results, "24 GiB cap demo": 400k B 9.44 tok/s, TTFT 683.8 s, footprint 33.19 GiB; 400k C 29.76 tok/s, footprint 24.40 GiB; 128k B 47.77 / 25.04 GiB, C 48.52 / 23.73 GiB; tokens identical to the main table.
[^cap1m]: BENCHMARK.md, Results, "24 GiB cap demo", 1M rows: C 28.88 tok/s, MLX peak 23.83 GiB, footprint 25.69 GiB, prefill step 4096; B not run, 61 GB free, needs 64.
[^capproto]: BENCHMARK.md, "24 GiB cap demo (32 GB-class Mac)": soft-limit behaviour and the note that it does not emulate swap.
[^s1m]: EXPERIMENTS.md, LTX-E5-S1M: stock at 1M, 31.64 tok/s over 128 tokens, lifetime footprint 52.22 GiB, n=1, separate bench run.
[^bmarm]: BENCHMARK.md, "Arms": arm A wired limit capped at 24 GiB on the shared Studio; arm C settings (3 GiB pool, margin 2, PLE on disk, `--no-hist-prefetch`); prefill step 8192 at 32k, 128k and 400k.
[^hw]: BENCHMARK.md, "Hardware and software": Mac Studio M3 Ultra 96 GiB, macOS 26.5.1, mlx and mlx_lm versions, model snapshot.
[^ids]: BENCHMARK.md, "Exactness (the headline correctness claim)" and Deviations 1: token-id sequences compared by `compare_ids.py` and md5.
[^rules]: PLAN.md section 1: owner decision 2026-12-08, no lossy modes.
[^arch]: PLAN.md section 2: 30 Gated DeltaNet and 10 full-attention layers, 512 blocks of 4 plus the open block (about 2,052 positions), 8 KB per block per layer, about 20 KB per token and 19.8 GiB at 1M.
[^decode]: PLAN.md section 4, items 1 to 4 and 7: K/V file with F_NOCACHE and pwrite, 3 GiB pool of about 38k blocks per layer, slot table, deferred check at layer L-4, pool fill at the first decode step.
[^margin]: PLAN.md section 4, item 5, and EXPERIMENTS.md LTX-E5-P4: margin 2 (top 2x512 candidates) kept, 31.17 against 32.66 tok/s at 400k for margin 1 against margin 2.
[^sort]: PLAN.md section 4, item 6, and EXPERIMENTS.md LTX-E5-P1: one argsort gives the top 512 and the margin, bit-identical.
[^ple]: PLAN.md section 2 and section 4 ("PLE on disk"): PLE tables 10.7 GiB, weights in RAM 18.39 GiB.
[^prefill]: PLAN.md section 4 ("Prefill") and EXPERIMENTS.md LTX-2b: 1M prefill peak 31.3 to 24.1 GiB.
[^cread]: PLAN.md section 10, P2c, and EXPERIMENTS.md LTX-E5-P2c: C direct-to-slot miss reader, switch CREAD, default on, compiled in `make_cache`.
[^exact]: PLAN.md section 6, "Exactness", and EXPERIMENTS.md LTX-E5-P2c: real_check 64/64 with the 0.25 GiB pool at 8,229 and 32,806 tokens.
[^fixes]: PLAN.md section 10, phase 0 (a), (b), (d), and EXPERIMENTS.md LTX-E5-0a, LTX-E5-0b, LTX-E5-0d.
[^spread]: BENCHMARK.md, "Reporting", and EXPERIMENTS.md LTX-E5-SB: ours spread 5 to 6 tok/s between separate runs at 32k and 128k.
[^prior]: PLAN.md section 3 and section 8: MSA2 and MFlashKV roles, related systems, and the engineering-not-algorithm statement.

## Built by Own Weights

Want models like this, built for you and running on your own hardware? → [ownweights.com](https://ownweights.com)

[^e9]: EXPERIMENTS.md LTX-E9 (launch gates: SSD table, cold-cache check, resume vs `save_prompt_cache`), commit dabc4ed.
[^fused]: EXPERIMENTS.md LTX-N9e (2026-12-11): package gate — package B = A + `merc_mlx/fused.py` + its install line; `merc verify` identical on 32k and 128k documents, plain and `--turbo` (4/4, 256 tokens each); plain decode +2.8-3.6% and `--turbo` +11.3-13.4% at all three lengths; every fused component first kept only when its 128 tokens matched the unfused md5 (LTX-N9b). Fastest exact decode 78.8 tok/s: PLAN.md LTX-N9 result, speed/FLOOR.md.
[^e11]: EXPERIMENTS.md LTX-E11 (BENCHMARK.md amendment 5), commit 10bde71; rows in bm/bmp_main_rows.jsonl and bm/bmp_cap_rows.jsonl.
