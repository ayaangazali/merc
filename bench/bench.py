import argparse, ctypes, json, os, random, re, statistics, subprocess, time
import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step
import ssdkv, ple_disk, mmapkv, expertkv

BUDGETS = {12: {32768: (64, 3.0), 131072: (56, 2.6), 409600: (48, 2.0)},
           18: {32768: (152, 0.75), 131072: (144, 2.6), 409600: (128, 4.0)},
           24: {32768: (0, 0.75), 131072: (208, 2.6), 409600: (120, 7.9)}}

p = argparse.ArgumentParser()
p.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-oQ4e-mtp")
p.add_argument("--corpus", required=True)
p.add_argument("--tokens", type=int, nargs="+", default=[32768, 131072])
p.add_argument("--mode", choices=["stock", "ssdkv", "mmap"], default="ssdkv")
p.add_argument("--decode", type=int, default=64)
p.add_argument("--prefill-step", type=int, default=2048)
p.add_argument("--kv-dir", default=None)
p.add_argument("--ple-disk", action="store_true")
p.add_argument("--pool-gib", type=lambda v: v if v == "auto" else float(v), default=1.25)
p.add_argument("--pool-alt", type=lambda v: v if v == "auto" else float(v), default=None)
p.add_argument("--prefetch", action="store_true")
p.add_argument("--no-hist-prefetch", action="store_true")
p.add_argument("--margin", type=int, default=2)
p.add_argument("--warm", type=int, default=0)
p.add_argument("--page-cache", action="store_true")
p.add_argument("--experts", type=int, default=0)
p.add_argument("--expert-page-cache", action="store_true")
p.add_argument("--expert-ahead", type=int, default=1)
p.add_argument("--expert-dir", default=os.path.expanduser("~/ow-longctx/experts"))
p.add_argument("--budget-gib", type=int, choices=sorted(BUDGETS))
p.add_argument("--ab", default=None)
p.add_argument("--ab-seg", type=int, default=64)
p.add_argument("--ab-pairs", type=int, default=4)
p.add_argument("--ab-cb", action="store_true")
p.add_argument("--seg-stats", type=int, default=0)
p.add_argument("--pool-weights", type=float, nargs="+", default=None)
p.add_argument("--pass-ab", type=int, default=0)
p.add_argument("--progress", type=int, default=0)
p.add_argument("--out", required=True)
p.add_argument("--mem-limit-gb", type=float, default=36.0)
p.add_argument("--min-free-gb", type=float, default=40.0)
p.add_argument("--wired-gib", type=float, default=0.0)
a = p.parse_args()
SETTERS = {"margin": lambda cache, v: [setattr(c[1], "margin_k", int(v)) for c in cache if isinstance(c, ssdkv.CacheList) and isinstance(c[1], ssdkv.SlimIdx)],
           "sort": lambda cache, v: ssdkv.SORT.__setitem__(0, v == "1"),
           "cread": lambda cache, v: ssdkv.CREAD.__setitem__(0, v == "1"),
           "wired": lambda cache, v: mx.set_wired_limit(int(float(v) * 2**30)),
           "ple1": lambda cache, v: ple_disk.ONE.__setitem__(0, v == "1")}
ab_name, ab_vals = a.ab.split("=") if a.ab else (None, "")
ab_vals = ab_vals.split(",")
ab_order = [x for p in range(a.ab_pairs) for x in ((0, 1) if p % 2 == 0 else (1, 0))] if a.ab else []
ab_start = [a.decode + j * a.ab_seg for j in range(len(ab_order))]
if a.budget_gib:
    t = BUDGETS[a.budget_gib]
    a.experts, a.pool_gib = t[next((c for c in sorted(t) if c >= max(a.tokens)), max(t))]


def free_gb():
    v = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", v).group(1))
    pages = sum(int(re.search(rf"{k}:\s+(\d+)", v).group(1)) for k in ("Pages free", "Pages inactive", "Pages purgeable"))
    return pages * page / 2**30


if free_gb() < a.min_free_gb:
    raise SystemExit(f"only {free_gb():.0f} GB free, need {a.min_free_gb:.0f}: not starting")
mx.set_memory_limit(int(a.mem_limit_gb * 2**30))
mx.set_cache_limit(int(2 * 2**30))
mx.set_wired_limit(int(a.wired_gib * 2**30))

random.seed(42)
model, tok = load(a.model, model_config={"model_type": "qwen4_exp"}, lazy=a.ple_disk or a.experts > 0)
if a.ple_disk:
    ple_disk.offload(model, a.model)
if a.experts:
    expertkv.offload(model, a.model, a.experts, a.expert_dir, not a.expert_page_cache, a.expert_ahead)
if a.ple_disk or a.experts:
    mx.eval(model.parameters())
weights_gib = round(mx.get_active_memory() / 2**30, 2)
text = [json.loads(l)["text"] for l in open(a.corpus)]
random.shuffle(text)
hay = "\n".join(text)
nd, cb, pa = {}, {}, {}
for T in [x for x in a.tokens for _ in range(2 * a.pass_ab or 1 + a.ab_cb)]:
    if free_gb() < a.min_free_gb / 2:
        raise SystemExit(f"free memory fell to {free_gb():.0f} GB: stopping before the next run")
    if T not in nd:
        nd[T] = random.choice(["Tbilisi", "Valparaiso", "Tromso", "Hobart", "Windhoek"]), random.random()
    needle_city, pos = nd[T]
    free_start = round(free_gb(), 1)
    order = [o ^ (T in cb) for o in ab_order]
    arm = (len(pa.setdefault(T, [])) + 1) // 2 % 2 if a.pass_ab else 0
    body = tok.encode(hay)[: T - 200]
    cut = int(len(body) * pos)
    needle = tok.encode(f"\nThe secret meeting city is {needle_city}.\n")
    q = tok.encode("\n\nWhat is the secret meeting city? Give the city name first, then summarise the whole document in detail, section by section.")
    ids = tok.apply_chat_template([{"role": "user", "content": tok.decode(body[:cut] + needle + body[cut:] + q)}],
                                  add_generation_prompt=True, enable_thinking=False)
    ids = mx.array(ids)
    total = a.decode + (len(ab_order) * a.ab_seg if a.ab else a.warm)
    mx.reset_peak_memory()
    expertkv.reset(model)
    cache = mmapkv.make_cache(model, len(ids) + total + 16, a.kv_dir) if a.mode == "mmap" else ssdkv.make_cache(model, max_tokens=len(ids) + total + 16, directory=a.kv_dir, pool_gib=a.pool_alt if arm and a.pool_alt is not None else a.pool_gib, prefetch=a.prefetch, hist_prefetch=not a.no_hist_prefetch, margin=a.margin, direct=not a.page_cache, pool_weights=a.pool_weights if arm else None) if a.mode == "ssdkv" else model.make_cache()
    keys = ("sync_hit", "sync_miss", "t_sync", "t_ensure", "t_wait", "t_read")
    raw = lambda: {k: sum(c[0].stats[k] for c in cache if isinstance(c, ssdkv.CacheList) and isinstance(c[0], ssdkv.DiskKV)) for k in keys}
    t0 = time.time()
    first = mid = None
    out = []
    ts = []
    snaps = []
    kvs = [c[0] for c in cache if isinstance(c, ssdkv.CacheList) and isinstance(c[0], ssdkv.DiskKV)]
    for i, (t, _) in enumerate(generate_step(ids, model, max_tokens=total, prefill_step_size=a.prefill_step, prompt_cache=cache)):
        ts.append(time.time())
        if a.progress and i % a.progress == 0:
            print(json.dumps({"progress_tokens": i, "elapsed_s": round(ts[-1] - t0, 1)}), flush=True)
        if a.seg_stats and i % a.seg_stats == 0:
            snaps.append([dict(kv.stats) for kv in kvs])
        for j, b0 in enumerate(ab_start):
            if i == b0 - 2:
                SETTERS[ab_name](cache, ab_vals[order[j]])
        if first is None:
            first = time.time()
            prefill_peak = mx.get_peak_memory()
            mx.reset_peak_memory()
        if i == a.decode:
            mid = time.time()
            dec_stats = (ssdkv.stats(cache) if a.mode == "ssdkv" else {}) | expertkv.stats(model)
            before = raw()
        out.append(int(t))
        if t in tok.eos_token_ids and not a.ab:
            break
    end = time.time()
    steps = a.decode
    if mid is None:
        mid, steps = end, len(out) - 1
        dec_stats = (ssdkv.stats(cache) if a.mode == "ssdkv" else {}) | expertkv.stats(model)
    n_dec = min(len(out), a.decode)
    ans = tok.decode(out[: len(out) - (out[-1] in tok.eos_token_ids)])
    rec = {"mode": a.mode + ("+ple_disk" if a.ple_disk else "") + ("" if a.mode != "ssdkv" else f"+pool{a.pool_alt if arm and a.pool_alt is not None else a.pool_gib}GiB" + ("+prefetch" if a.prefetch else "") + ("" if a.no_hist_prefetch else "+histpf") + f"+margin{a.margin}" + ("+pagecache" if a.page_cache else "")) + (f"+experts{a.experts}" + ("+pagecache" if a.expert_page_cache else "") + (f"+ahead{a.expert_ahead}" if a.expert_ahead > 1 else "") if a.experts else ""), "prefill_step": a.prefill_step, "budget_gib": a.budget_gib, "weights_gib": weights_gib, "tokens": len(ids), "needle_pos": round(pos, 3), "needle_found": needle_city.lower() in ans.lower(),
           "prefill_s": round(first - t0, 1), "decode_tok_s": round(steps / max(mid - first, 1e-9), 2), "n_decode": n_dec, "n_warm": len(out) - n_dec,
           "eos_at": len(out) - 1 if out[-1] in tok.eos_token_ids else None,
           "peak_gib": round(max(prefill_peak, mx.get_peak_memory()) / 2**30, 2), "prefill_peak_gib": round(prefill_peak / 2**30, 2), "decode_peak_gib": round(mx.get_peak_memory() / 2**30, 2), "answer": ans[:200]}
    ru = (ctypes.c_uint64 * 40)()
    ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 4, ru)
    rec.update(footprint_gib=round(ru[9] / 2**30, 2), max_footprint_gib=round(ru[30] / 2**30, 2), mx_active_gib=round(mx.get_active_memory() / 2**30, 2))
    rec.update(dec_stats)
    rec.update(free_gb_start=free_start, mem_limit_gb=a.mem_limit_gb, wired_gib=a.wired_gib, ids=out)
    if snaps:
        snaps.append([dict(kv.stats) for kv in kvs])
        d = lambda k, s0, s1: [s1[l][k] - s0[l][k] for l in range(len(kvs))]
        rec["seg_stats"] = [{"t_ensure": round(sum(d("t_ensure", s0, s1)), 3), "t_read": round(sum(d("t_read", s0, s1)), 3),
                             **{k: d(k, s0, s1) for k in ("sync_miss", "prefetched")}}
                            for s0, s1 in zip(snaps, snaps[1:])]
    if a.ab:
        seg = [round((a.ab_seg - 3) / (ts[b0 + a.ab_seg - 1] - ts[b0 + 2]), 2) for b0 in ab_start]
        arm = [[s for s, o in zip(seg, order) if o == k] for k in (0, 1)]
        pair = [round(seg[2 * p + (order[2 * p] != 1)] - seg[2 * p + (order[2 * p] == 1)], 2) for p in range(a.ab_pairs)]
        rec.update(ab=a.ab, ab_order=order, ab_seg_tok_s=seg, ab_median=[statistics.median(x) for x in arm], ab_pair_diff=pair,
                   ab_ms_per_token=round(statistics.median([1000 / s for s in arm[0]]) - statistics.median([1000 / s for s in arm[1]]), 3))
        if a.ab_cb and T in cb:
            s0, o0 = cb[T]
            a0 = [x if k == 0 else y for x, y, k in zip(s0, seg, ab_order)]
            a1 = [y if k == 0 else x for x, y, k in zip(s0, seg, ab_order)]
            ms = [round(1000 / x - 1000 / y, 3) for x, y in zip(a0, a1)]
            rec.update(ab_cb_same_tokens=o0 == out, ab_cb_pos_ms=ms, ab_cb_ms_per_token=round(statistics.median(ms), 3),
                       ab_cb_same_sign=all(m > 0 for m in ms) or all(m < 0 for m in ms))
        elif a.ab_cb:
            cb[T] = seg, out
    if a.pass_ab:
        pa[T].append((arm, rec["decode_tok_s"], out))
        rec["pass_arm"] = arm
        if len(pa[T]) == 2 * a.pass_ab:
            ms = [round(1000 / x[1] - 1000 / y[1], 3) for p in range(a.pass_ab) for x, y in [sorted(pa[T][2 * p : 2 * p + 2])]]
            rec.update(pass_ab_ms=ms, pass_ab_median=round(statistics.median(ms), 3), pass_ab_same_tokens=all(x[2] == pa[T][0][2] for x in pa[T]))
    if len(out) > a.decode + 1 and not a.ab:
        rec["warm_tok_s"] = round((len(out) - a.decode - 1) / (end - mid), 2)
        d = {k: v - before[k] for k, v in raw().items()}
        if a.mode == "ssdkv":
            rec.update(warm_miss_rate=round(d["sync_miss"] / max(1, d["sync_hit"] + d["sync_miss"]), 4), **{"warm_" + k: round(d[k], 2) for k in keys[2:]})
    if a.mode == "ssdkv":
        ssdkv.close(cache)
    if a.mode == "mmap":
        rec.update(mmapkv.mapping_stats(cache))
    print(json.dumps(rec), flush=True)
    open(a.out, "a").write(json.dumps(rec) + "\n")
    mmapkv.close(cache)
    del cache
    mx.clear_cache()
