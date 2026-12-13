import argparse
import os
import sys
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step

from merc_mlx import ple_disk

BUDGETS = {16: (12, {409600: (64, 2.0)}),
           24: (18, {32768: (152, 0.75), 131072: (144, 2.6), 409600: (128, 4.0)})}

MODEL = "mlx-community/Qwen4-35B-A3B-4bit-text"
REVISION = "a273992c21ffb7ce7fdfd67c360a6497d5bb364f"


def add_args(p):
    p.add_argument("prompt_file", nargs="?", help="prompt text file; stdin when omitted")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--prefill-step", type=int, default=8192 if mx.metal.is_available() else 1024)
    p.add_argument("--pool-gib", default="auto")
    p.add_argument("--kv-dir", default=None)
    p.add_argument("--no-ple-disk", dest="ple_disk", action="store_false")
    p.add_argument("--mem-limit-gb", type=float, default=36.0)
    p.add_argument("--mac-gb", type=int, choices=[16, 24, 32], help="16 or 24: memory-saving mode for 16 / 24 GB Macs (experts read from the SSD)")
    p.add_argument("--turbo", action="store_true", help="faster decode by exact speculative decoding (32 GB+ Macs, same tokens as stock)")
    p.add_argument("--mtp", default=None, help=argparse.SUPPRESS)
    p.add_argument("--expert-dir", default=os.path.expanduser("~/.cache/merc/experts"), help="where the one-time 17 GB expert file is built")
    return p


def mac_gb(a):
    return a.mac_gb or 32


def prefill_step(a):
    return min(a.prefill_step, 2048 if a.turbo else 4096 if mac_gb(a) == 16 else a.prefill_step)


def lite(a, n_tokens):
    if mac_gb(a) not in BUDGETS:
        return None
    gib, t = BUDGETS[mac_gb(a)]
    return gib, t[next((c for c in sorted(t) if c >= n_tokens), max(t))]


def setup(a, size_text=""):
    lt = lite(a, 0)
    mx.set_memory_limit(int((lt[0] if lt else a.mem_limit_gb) * 2**30))
    mx.set_cache_limit(int((0.5 if mac_gb(a) == 16 else 2) * 2**30))
    a.prefill_step = prefill_step(a)
    if os.path.isdir(a.model):
        path = a.model
    else:
        from huggingface_hub import snapshot_download
        path = snapshot_download(a.model, revision=REVISION if a.model == MODEL else None)
    model, tok = load(path, model_config={"model_type": "qwen4_exp"}, lazy=a.ple_disk or bool(lt))
    if a.ple_disk:
        ple_disk.offload(model, path)
    text = open(a.prompt_file).read() if a.prompt_file else sys.stdin.read()
    ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, enable_thinking=False)
    if lt:
        from merc_mlx import expertkv

        n = len(ids) + len(tok.encode(size_text))
        gib, (experts, pool_gib) = lite(a, n)
        a.pool_gib = str(pool_gib)
        if not os.path.exists(os.path.join(a.expert_dir, f"layer{len(model.layers) - 1:02d}.bin")):
            print(f"[merc] building the SSD expert file in {a.expert_dir} (one time, about 17 GB)", file=sys.stderr, flush=True)
        expertkv.offload(model, path, experts, a.expert_dir)
        print(f"[merc] {mac_gb(a)} GB mode: {experts} of 256 experts per layer in memory, {pool_gib} GiB K/V pool, {gib} GiB budget", file=sys.stderr, flush=True)
    if a.ple_disk or lt:
        mx.eval(model.parameters())
    return model, tok, mx.array(ids)


def pool(a, ssdkv):
    if a.pool_gib != "auto":
        return float(a.pool_gib)
    info = (getattr(mx, "device_info", None) or mx.metal.device_info)()
    budget = (info.get("max_recommended_working_set_size") or info.get("free_memory", 0)) / 2**30
    ssdkv.AUTO_CAP_GIB = max(1.0, min(10.0, budget - 21.5))
    return "auto"


def flash_cache(model, a, n_prompt):
    from merc_mlx import ssdkv

    if not lite(a, 0):
        from merc_mlx import fused

        fused.install(turbo=a.turbo)
    return ssdkv.make_cache(model, max_tokens=n_prompt + a.max_tokens + 16, directory=a.kv_dir, pool_gib=pool(a, ssdkv), hist_prefetch=False)


def max_footprint_gib():
    import ctypes

    if sys.platform != "darwin":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    ru = (ctypes.c_uint64 * 40)()
    ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 4, ru)
    return ru[30] / 2**30


def turbo(model, tok, ids, cache, a, on_token=None):
    import mlx.nn as nn
    from huggingface_hub import hf_hub_download

    from merc_mlx import mtp, spec

    head = mtp.MTP(model.args.text)
    nn.quantize(head, group_size=64, bits=4, class_predicate=lambda p, m: hasattr(m, "to_quantized") and not p.endswith("mlp.gate"))
    head.load_weights(a.mtp or hf_hub_download("ayaangazali/merc", "mtp4.safetensors"), strict=True)
    mx.eval(head.parameters())
    eos = set(tok.eos_token_ids)
    dr = mtp.Drafter(model, head, ids.tolist())
    dr.attach(True)
    st = {}
    try:
        out = spec.generate(model, ids.tolist(), cache, a.max_tokens, k=2, prefill_step=a.prefill_step, drafter=dr, stats=st, eos=eos, exact="bexact")
    finally:
        dr.attach(False)
    first = time.time() - (time.perf_counter() - st["t_first"])
    out = out[: next((i for i, t in enumerate(out) if t in eos), len(out))]
    for t in out:
        if on_token:
            on_token(t)
    return out, first, time.time()


def _prefill_lm(model, ids, cache, step, hold_cap=1 << 30):
    from mlx_lm.layers.attention import create_attention_mask
    from mlx_lm.layers.recurrent import create_ssm_mask

    m = model.model
    n = ids.shape[1]
    parts = [ids[:, s : s + step] for s in range(0, n, step)]
    if len(parts) < 2 or n * m.embed_tokens.weight.shape[-1] * m.hc * 2 > hold_cap:
        return False
    embs = [m.embed_tokens(p) for p in parts]
    ac = cache[m.first_attention]
    mask = create_attention_mask(embs[0], cache=ac[0] if ac is not None else None)
    conv_mask = create_ssm_mask(embs[0], cache=cache[m.first_linear])
    if not isinstance(mask, str) or conv_mask is not None:
        return False
    hs = [mx.tile(e, (1, 1, m.hc)) for e in embs]
    del embs
    for layer, c in zip(m.layers, cache):
        for j, p in enumerate(parts):
            hs[j] = layer(hs[j], mask=mask, conv_mask=conv_mask, cache=c, ids=p)
            mx.eval(hs[j])
        mx.clear_cache()
    return True


def run(model, tok, ids, cache, a, on_token=None):
    if a.turbo:
        return turbo(model, tok, ids, cache, a, on_token)
    if lite(a, 0) and not os.environ.get("MERC_CHUNK_MAJOR") and ids.size > a.prefill_step + 1:
        if _prefill_lm(model, ids[None, :-1], cache, a.prefill_step):
            ids = ids[-1:]
    out = []
    first = None
    for t, _ in generate_step(ids, model, max_tokens=a.max_tokens, prefill_step_size=a.prefill_step, prompt_cache=cache):
        t = int(t)
        if first is None:
            first = time.time()
        if t in tok.eos_token_ids:
            break
        out.append(t)
        if on_token:
            on_token(t)
    return out, first, time.time()


def main():
    from merc_mlx import ssdkv

    p = add_args(argparse.ArgumentParser(prog="python -m merc_mlx.generate"))
    a = p.parse_args()
    if a.turbo and lite(a, 0):
        p.error("--turbo needs a 32 GB or larger Mac; it cannot be combined with --mac-gb 16 or 24")
    model, tok, ids = setup(a)
    cache = flash_cache(model, a, len(ids))
    det = tok.detokenizer
    det.reset()

    def emit(t):
        det.add_token(t)
        print(det.last_segment, end="", flush=True)

    mx.reset_peak_memory()
    t0 = time.time()
    try:
        out, first, end = run(model, tok, ids, cache, a, emit)
    finally:
        ssdkv.close(cache)
    det.finalize()
    print(det.last_segment, flush=True)
    steps = max(len(out) - 1, 0)
    rate = steps / (end - first) if first and end > first else 0.0
    print(f"[merc] prompt {len(ids)} tok | ttft {first - t0:.1f} s | decode {rate:.2f} tok/s over {steps} steps | peak {mx.get_peak_memory() / 2**30:.2f} GiB | max footprint {max_footprint_gib():.2f} GiB", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
