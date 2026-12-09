import json, statistics, sys

ARM = lambda r: "C ours" if r["mode"].startswith("ssdkv") else ("B stock, PLE on disk" if "ple_disk" in r["mode"] else "A stock, wired 24")
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
cells = {}
for r in rows:
    cells.setdefault((r["tokens"], ARM(r)), []).append(r)
f = lambda xs: f"{statistics.median(xs):.2f} [{min(xs):.2f}, {max(xs):.2f}]" if len(xs) > 1 else f"{xs[0]:.2f}"
print("| context | arm | n | decode tok/s | TTFT s | MLX peak GiB | max footprint GiB | needle | free GB at start | generated tokens |")
print("|---|---|---|---|---|---|---|---|---|---|")
for (T, arm), rs in sorted(cells.items()):
    print(f"| {T:,} | {arm} | {len(rs)} | {f([r['decode_tok_s'] for r in rs])} | {f([r['prefill_s'] for r in rs])} | {f([r['peak_gib'] for r in rs])} | {f([r['max_footprint_gib'] for r in rs])} | {sum(r['needle_found'] for r in rs)}/{len(rs)} | {min(r['free_gb_start'] for r in rs)}-{max(r['free_gb_start'] for r in rs)} | {','.join(str(len(r['ids'])) for r in rs)} |")
