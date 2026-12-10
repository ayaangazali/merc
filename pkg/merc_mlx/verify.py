import argparse
import json
import subprocess
import sys

from merc_mlx.generate import add_args, flash_cache, prefill_step, run, setup


def main():
    p = add_args(argparse.ArgumentParser(prog="python -m merc_mlx.verify"))
    p.add_argument("--stock-only", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if not a.prompt_file:
        p.error("verify needs a prompt file")
    if a.stock_only:
        a.prefill_step = prefill_step(a)
        a.mac_gb, a.turbo = 32, False
        model, tok, ids = setup(a)
        print(json.dumps(run(model, tok, ids, model.make_cache(), a)[0]), flush=True)
        return
    child = subprocess.run([sys.executable, "-m", "merc_mlx.verify", "--stock-only", *sys.argv[1:]], stdout=subprocess.PIPE, text=True, check=True)
    s = json.loads(child.stdout.strip().splitlines()[-1])
    from merc_mlx import ssdkv

    model, tok, ids = setup(a)
    cache = flash_cache(model, a, len(ids))
    try:
        f = run(model, tok, ids, cache, a)[0]
    finally:
        ssdkv.close(cache)
    d = next((i for i, (x, y) in enumerate(zip(s, f)) if x != y), None)
    if d is None and len(s) != len(f):
        d = min(len(s), len(f))
    print(json.dumps({"prompt_tokens": len(ids), "stock_tokens": len(s), "merc_tokens": len(f), "identical": d is None, "first_divergence": d}), flush=True)
    raise SystemExit(0 if d is None else 1)


if __name__ == "__main__":
    main()
