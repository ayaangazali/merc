import argparse
import os
import sys
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step

from deadlift_mlx import ple_disk

MODEL = "mlx-community/Qwen4-35B-A3B-4bit-text"
REVISION = "a273992c21ffb7ce7fdfd67c360a6497d5bb364f"


def add_args(p):
    p.add_argument("prompt_file", nargs="?", help="prompt text file; stdin when omitted")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--prefill-step", type=int, default=8192)
    p.add_argument("--pool-gib", default="auto")
    p.add_argument("--kv-dir", default=None)
    p.add_argument("--no-ple-disk", dest="ple_disk", action="store_false")
    p.add_argument("--mem-limit-gb", type=float, default=36.0)
    return p


def setup(a):
    mx.set_memory_limit(int(a.mem_limit_gb * 2**30))
    mx.set_cache_limit(int(2 * 2**30))
    if os.path.isdir(a.model):
        path = a.model
    else:
        from huggingface_hub import snapshot_download
        path = snapshot_download(a.model, revision=REVISION if a.model == MODEL else None)
    model, tok = load(path, model_config={"model_type": "qwen4_exp"}, lazy=a.ple_disk)
    if a.ple_disk:
        ple_disk.offload(model, path)
        mx.eval(model.parameters())
    text = open(a.prompt_file).read() if a.prompt_file else sys.stdin.read()
    ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, enable_thinking=False)
    return model, tok, mx.array(ids)


def pool(a, ssdkv):
    if a.pool_gib != "auto":
        return float(a.pool_gib)
    info = (getattr(mx, "device_info", None) or mx.metal.device_info)()
    budget = info.get("max_recommended_working_set_size", 0) / 2**30
    ssdkv.AUTO_CAP_GIB = max(1.0, min(10.0, budget - 21.5))
    return "auto"


def flash_cache(model, a, n_prompt):
    from deadlift_mlx import ssdkv

    return ssdkv.make_cache(model, max_tokens=n_prompt + a.max_tokens + 16, directory=a.kv_dir, pool_gib=pool(a, ssdkv), hist_prefetch=False)


def run(model, tok, ids, cache, a, on_token=None):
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
    from deadlift_mlx import ssdkv

    a = add_args(argparse.ArgumentParser(prog="python -m deadlift_mlx.generate")).parse_args()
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
    print(f"[deadlift] prompt {len(ids)} tok | ttft {first - t0:.1f} s | decode {rate:.2f} tok/s over {steps} steps | peak {mx.get_peak_memory() / 2**30:.2f} GiB", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
