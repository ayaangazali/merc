import hashlib, json, sys

ARM = lambda r: "C" if r["mode"].startswith("ssdkv") else ("B" if "ple_disk" in r["mode"] else "A")
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
ref, n = {}, {}
for r in rows:
    T, a = r["tokens"], ARM(r)
    n[(T, a)] = n.get((T, a), 0) + 1
    ids = r["ids"]
    base = ref.setdefault(T, ids)
    d = next((i for i, (x, y) in enumerate(zip(base, ids)) if x != y), None)
    if d is None and len(ids) != len(base):
        d = min(len(ids), len(base))
    print(json.dumps({"arm": a, "context": T, "run": n[(T, a)], "mem_limit_gb": r["mem_limit_gb"], "wired_gib": r["wired_gib"], "prefill_step": r["prefill_step"],
                      "decode_tok_s": r["decode_tok_s"], "ttft_s": r["prefill_s"], "peak_gib": r["peak_gib"], "decode_peak_gib": r["decode_peak_gib"],
                      "max_footprint_gib": r["max_footprint_gib"], "needle_found": r["needle_found"], "free_gb_start": r["free_gb_start"],
                      "n_tokens": len(ids), "ids_md5": hashlib.md5(json.dumps(ids).encode()).hexdigest(), "first_divergence": d}))
