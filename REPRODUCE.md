# Reproducing the Deadlift benchmark (Version 1, exact mode)

`run_benchmark.sh` runs the pre-registered protocol in `BENCHMARK.md` on your Mac. It runs Qwen4-35B-A3B (4-bit MLX) at 32k, 128k and 400k tokens of context and compares stock `mlx_lm` with Deadlift. Deadlift keeps the full-attention K/V cache on the SSD and reads PLE tables from disk. The headline claim is exactness: at every length, every arm must generate the same greedy tokens. The script checks this with an md5 of the token ids.

## What runs

Four arms; `ARMS` picks which run (default `A B V`). Each run is a separate process, and the runs go round-robin within each length (A, B, V, A, B, V, A, B, V). The order is 32k, then 128k, then 400k.

| arm | what | `bench.py` flags |
|---|---|---|
| A | stock, PLE tables in RAM, wired limit 24 GiB | `--mode stock --wired-gib 24 --mem-limit-gb 80` |
| B | stock, PLE tables read from disk | `--mode stock --ple-disk --mem-limit-gb 80` |
| C | Deadlift, main benchmark setting: SSD K/V, 3 GiB GPU block pool, PLE on disk | `--mode ssdkv --ple-disk --pool-gib 3 --margin 2 --no-hist-prefetch --mem-limit-gb 36` |
| V | Deadlift V1 (the installed default): SSD K/V, pool sized to the whole context up to 10 GiB, PLE on disk | `--mode ssdkv --ple-disk --pool-gib auto --margin 2 --no-hist-prefetch --mem-limit-gb 36` |

Every run also gets `--tokens T --decode 256 --prefill-step 8192 --min-free-gb <need>`, with T = 32768, 131072 or 409600.

Fixed inside `bench.py`:
- seed 42: the documents are shuffled with it, and the needle city and depth are drawn from it;
- the needle sentence "The secret meeting city is X.";
- the LTX-E5-0c question: "What is the secret meeting city? Give the city name first, then summarise the whole document in detail, section by section.";
- the chat template with thinking off;
- greedy decoding, with a stop at EOS.

The prompt is the shuffled corpus cut to T - 200 tokens, with the needle inserted and the question appended.

Arm A's 24 GiB wired limit was set for the shared Studio. `mlx_lm generate` on its own wires up to Metal's recommended working set. Keep 24 so your numbers compare with ours.

## Hardware

- An Apple Silicon Mac. Published numbers: Mac Studio, M3 Ultra, 96 GiB, 60-core GPU, macOS 26.5.1.
- Free memory. The script counts free, inactive and purgeable pages as free, the same way `bench.py` does. A run starts only if free memory is at least its expected footprint plus `HEADROOM_GB` (default 12). With the default, the thresholds in GB are:

  | arm | 32k | 128k | 400k |
  |---|---|---|---|
  | A | 48 | 52 | 60 |
  | B | 36 | 40 | 48 |
  | C | 36 | 36 | 36 |
  | V | 36 | 36 | 44 |

  The full protocol needs 60 GB free at the start of an arm A run at 400k, so in practice it needs a 96 GB-class Mac. When a cell cannot start, the script records it as "not run (free X GB, needs Y)", the same rule BENCHMARK.md uses.
- Smaller Macs. Run `ARMS="B C"` or `ARMS=C` (arm C's 3 GiB pool is closest to what the auto pool gets on a 32 GB Mac). To go under the default thresholds, lower `HEADROOM_GB`. This lowers the guard's kill floor by the same amount, so you risk heavy swapping. Our measured lifetime footprint is 25.1 / 25.4 / 26.2 GB (23.4 / 23.7 / 24.4 GiB) for arm C and 25.1 / 25.4 / 30.5 GB (23.4 / 23.7 / 28.4 GiB) for arm V at 32k / 128k / 400k. A run on a real 32 GB Mac: pending.
- Disk:
  - The model snapshot is about 31 GB (19.7 GB of weights plus 11.5 GB of PLE tables).
  - Arms C and V write a K/V temp file of about 20 KB per token, roughly 8.4 GB at 400k, and deletes it when the run ends. By default it goes in `$TMPDIR` on the internal SSD. Set `KV_DIR` to use another location. A slower drive will change arm C's and V's speed (not measured).
  - The script requires 10 GB free on the K/V disk.
- The Xcode command line tools (`xcode-select --install`). Arms C and V compile `rd.c`, the C batch reader, with `cc` on first use.

## Software

The published run used mlx 0.32.5, mlx-metal 0.32.5 and mlx_lm 0.32.3.dev26+g3c5fda5c2 (mlx-lm git commit 3c5fda5c2):

```
uv venv --python 3.12 ~/longctx-venv
uv pip install -p ~/longctx-venv mlx==0.32.5 mlx-metal==0.32.5 "mlx-lm @ git+https://github.com/ml-explore/mlx-lm.git@3c5fda5c2"
```

If pip cannot resolve the short hash, clone mlx-lm, check out `3c5fda5c2`, and install from the checkout.

The model is `mlx-community/Qwen4-35B-A3B-4bit-text` at revision `a273992c21ffb7ce7fdfd67c360a6497d5bb364f`. The script downloads it with `huggingface_hub` unless `MODEL` points to an existing snapshot directory. It must be a local directory, because the PLE-on-disk path reads the `.safetensors` files directly.

## Corpus

`bench.py --corpus` takes a JSONL file with one document per line, `{"text": "..."}`. It shuffles the documents with seed 42 and joins them with newlines. It then tokenizes the result and cuts it to the context.

Our runs used excerpts from lease agreements filed publicly with the US SEC. That corpus is not shipped with this release.

`bench/make_public_corpus.py` builds a public substitute: 60 English public-domain books from Project Gutenberg, up to 120,000 characters each, about 1.78M Qwen4 tokens. `bench/corpus_public_manifest.json` lists every book with its md5 and the corpus md5 (48ecad8c9be37ae47a4e4fc51ea867d5), so you can check you built the same file:

```
python3 bench/make_public_corpus.py --out corpus_public.jsonl --manifest my_manifest.json
```

No numbers in this release were measured on it.

To use another corpus, use any long public text, such as several public-domain books. Split it into documents, one per line. The 400k context needs at least about 410k tokens of text after tokenization. A shorter corpus silently gives a shorter prompt, so check the "prompt tokens" in the summary. This turns a folder of `.txt` files into a corpus, one paragraph per document:

```
python3 - books/ <<'PY'
import json, pathlib, sys
with open("corpus.jsonl", "w") as f:
    for p in sorted(pathlib.Path(sys.argv[1]).glob("*.txt")):
        for part in p.read_text(errors="ignore").split("\n\n"):
            if part.strip():
                f.write(json.dumps({"text": part.strip()}) + "\n")
PY
```

With a different corpus, the results will differ from ours:
- The prompt tokens differ, so the generated tokens and their md5 differ from the ones in `bm/`.
- The needle city and depth differ. The shuffle uses up the seed-42 random state in proportion to the document count, so the needle depth depends on how many documents there are. Ours was 0.889. Each run records `needle_pos`, and the summary prints it.
- The answer length differs, so EOS comes at a different token. Decode tok/s covers only the tokens generated before EOS.
- Arm C's speed depends on how many of its block picks miss the GPU pool (arm V has no misses up to 400k). That depends on the text and the answer, so absolute tok/s will move.

What must not change on any corpus: at each context, every arm and every run produce one md5.

## Running

From the directory that holds `run_benchmark.sh`:

```
PYTHON=~/longctx-venv/bin/python CORPUS=/path/to/corpus.jsonl OUT=~/longctx_bm ./run_benchmark.sh
```

| variable | default | meaning |
|---|---|---|
| `CORPUS` | required | the corpus JSONL file |
| `MODEL` | downloaded snapshot | local snapshot directory of the pinned model |
| `PYTHON` | `python3` | Python with mlx and mlx-lm installed |
| `OUT` | `./longctx_bm` | output directory; must not already hold `bm_*.jsonl` |
| `N` | 3 | runs per cell |
| `CONTEXTS` | `32768 131072 409600` | `--tokens` values |
| `ARMS` | `A B V` | arms to run (A, B, C, V) |
| `HEADROOM_GB` | 12 | added to each footprint for the start check, and the guard's kill floor |
| `KV_DIR` | `$TMPDIR` | where arms C and V write their K/V file |
| `SRC` | `bench/` next to `run_benchmark.sh`, or else the script's parent directory | directory holding `bench.py`, `ssdkv.py`, `ple_disk.py`, `mmapkv.py`, `expertkv.py`, `rd.c`, `guard.sh`, `bm_sum.py` and `bm_rows.py` |

Before any run, the script checks:
- that the Mac is Apple Silicon;
- that `cc` is installed;
- that the corpus exists;
- that `SRC` holds every file in the `SRC` row above;
- that `mlx_lm` has the `qwen4_exp` model;
- that the model directory has safetensors;
- that there is enough disk space for the K/V file.

It then prints the Mac, the versions and the free memory. Each run goes through `guard.sh`, which kills the run if free memory falls below `HEADROOM_GB` (exit code 99). Close other heavy apps first, and run nothing else on the GPU while it runs.

## Expected runtimes

From the BENCHMARK.md chain on the M3 Ultra. Wall clock includes loading the model for every run.

| context | runs (A, B, C) | wall clock | TTFT per run, B / C | TTFT per run, V (V1 benchmark) |
|---|---|---|---|---|
| 32k | 9 | about 5 min | 17.4 / 20.5 s | 20.5 s |
| 128k | 9 | about 14 min | 80.6 / 95.8 s | 97.0 s |
| 400k | 8 | about 48 min | 312.5 / 390.6 s | 384.3 s |

That is about 67 minutes in total for arms A, B and C, plus the model download; arm V takes about as long as arm C. Other Macs: not measured. Prefill dominates the wall clock and runs on the GPU, so the time follows GPU throughput.

## Reading the output

The script prints three blocks.

1. **Cells**, from `bm_sum.py`, one row per context and arm. `bm_sum.py` and `bm_rows.py` label every Deadlift run "C", whatever its pool, so run C and V in separate `OUT` directories if you want both. `context` is the actual prompt length in tokens. Then n, then decode tok/s, TTFT (time to first token, which includes the full prefill), MLX peak GiB and max footprint GiB, each as median [min, max] over the runs. Then the needle hits, the free GB at start, and the tokens generated per run.
2. **Token identity**, one line per context: the arms that ran, the generated length, the needle depth, the distinct md5 values, and `identical: yes` or `identical: no (<arm> diverges at token i)`. Expect exactly one md5 and `identical: yes` at every context. Anything else is an exactness failure. Please report it with `rows.jsonl`.
3. **Not run or failed**: cells skipped by the free-memory check, and runs that exited non-zero, with the path to each log.

Files in `OUT`:
- `bm_<32k|128k|400k>.jsonl`: raw `bench.py` records, with the full token ids and the first 200 characters of the answer.
- `rows.jsonl`: one row per run from `bm_rows.py`, with the md5 and no text. Share this one if your corpus is private.
- `logs/`: one log per run.
- `not_run.txt`.

Our numbers (BENCHMARK.md, decode tok/s median [min, max], lifetime max footprint GiB). Main benchmark, arms A, B and C:

| context | A stock | B stock, PLE on disk | C ours |
|---|---|---|---|
| 32k | 52.39 [50.97, 52.73], 34.43 | 51.03 [49.73, 51.06], 23.66 | 46.68 [46.50, 48.58], 23.37 |
| 128k | 49.12 [47.79, 49.25], 38.02 | 48.61 [48.07, 49.29], 27.30 | 46.15 [43.30, 50.58], 23.68 |
| 400k | 42.34 [42.11, 42.58] (n=2), 46.44 | 41.92 [41.24, 41.97], 35.72 | 29.76 [29.08, 30.29], 24.43 |

Things to know when comparing:
V1 benchmark (BENCHMARK.md amendment 1, a separate session), arms B and V:

| context | B stock, PLE on disk | V Deadlift V1 |
|---|---|---|
| 32k | 51.35 [51.34, 51.36], 23.80 | 47.74 [46.44, 50.30], 23.37 |
| 128k | 48.81 [43.06, 49.36], 27.25 | 45.16 [39.53, 50.40], 23.67 |
| 400k | 43.08 [42.90, 43.15], 35.69 | 49.35 [47.87, 49.84], 28.43 |
| 1M | not run | 27.82 (n=1), 32.35 |

- Separate processes vary. Arm C's 128k range covers both stock medians.
- At 128k our answer hit EOS at token 103, so decode there covers 103 steps.
- At 400k, arm C misses more of its picks as the answer goes on (3.86% over 256 tokens), which is why it is lower there. Arm V holds the whole 400k context in a 7.8 GiB pool and misses none.

## Not covered by the script

- **1M tokens.** `--tokens 1048544 --prefill-step 4096`, with start thresholds A 72, B 64, C 40 and V 46 GB. Stock at 1M was not run in this benchmark (61 GB free, needs 64); a separate run is in EXPERIMENTS.md LTX-E5-S1M.
- **The 24 GiB cap demo.** Arms B and C at 128k, 400k and 1M with `--mem-limit-gb 24`, n=1, `--progress 16`, and a 45-minute timeout (`perl -e 'alarm 2700; exec ...'`). The flags and results are in BENCHMARK.md.

## Version 1 status

| item | status |
|---|---|
| automatic pool sizing (`--pool-gib auto`, arm V) | done (EXPERIMENTS.md LTX-V1-1) |
| short-context gap (32k: V 47.74 against B 51.35 tok/s) | not closed; host-bound (LTX-V1-2) |
| exact speculative decoding | not in V1 (LTX-V1-3) |
| 1M token identity against stock | pending |
| run on a real 32 GB Mac | pending |
