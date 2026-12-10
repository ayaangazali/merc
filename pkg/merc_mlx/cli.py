import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile

USAGE = """usage: merc <command> [options]

commands:
  chat [doc.txt]     interactive chat; an optional document opens the first turn
  verify doc.txt     check merc output is token-identical to stock mlx_lm
  bench              quick decode tok/s check on a synthetic prompt
  doctor             print environment, memory, GPU limit and disk space

run 'merc <command> --help' for options"""


def chat(argv):
    import mlx.core as mx

    from merc_mlx import generate, ssdkv

    p = generate.add_args(argparse.ArgumentParser(prog="merc chat"))
    p.add_argument("--max-context", type=int, default=1 << 20, help="total tokens the session may hold")
    p.set_defaults(max_tokens=2048)
    a = p.parse_args(argv)
    if a.turbo:
        p.error("--turbo works with python -m merc_mlx.generate and merc verify, not chat yet")
    doc, a.prompt_file = a.prompt_file, os.devnull
    print("[merc] loading model...", file=sys.stderr, flush=True)
    model, tok, _ = generate.setup(a, open(doc).read() if doc else "")
    cache = ssdkv.make_cache(model, max_tokens=a.max_context, directory=a.kv_dir, pool_gib=generate.pool(a, ssdkv), hist_prefetch=False)
    det = tok.detokenizer
    sep = tok.encode("\n", add_special_tokens=False)
    used, ended = 0, None

    def emit(t):
        det.add_token(t)
        print(det.last_segment, end="", flush=True)

    print("[merc] ready. Ctrl-D or Ctrl-C to quit.", file=sys.stderr, flush=True)
    try:
        while True:
            try:
                q = input("\n>> ")
            except EOFError:
                break
            if not q.strip():
                continue
            if doc:
                q = open(doc).read() + "\n\n" + q
                doc = None
            ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, enable_thinking=False)
            if ended is not None:
                ids = ([] if ended else [tok.eos_token_id]) + sep + ids
            if used + len(ids) + a.max_tokens > a.max_context:
                print(f"[merc] context full ({used} of {a.max_context} tokens); start a new chat or raise --max-context", file=sys.stderr)
                break
            det.reset()
            out, first, end = generate.run(model, tok, mx.array(ids), cache, a, emit)
            det.finalize()
            print(det.last_segment, flush=True)
            ended = len(out) < a.max_tokens
            used += len(ids) + len(out) + ended
            rate = (len(out) - 1) / (end - first) if first and end > first and len(out) > 1 else 0.0
            print(f"[merc] context {used} tok | {rate:.1f} tok/s", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        print(file=sys.stderr)
    finally:
        ssdkv.close(cache)


def verify(argv):
    os.execv(sys.executable, [sys.executable, "-m", "merc_mlx.verify", *argv])


def bench(argv):
    p = argparse.ArgumentParser(prog="merc bench", epilog="other options are passed to python -m merc_mlx.generate")
    p.add_argument("--context", type=int, default=4096, help="approximate prompt length in tokens")
    p.add_argument("--max-tokens", type=int, default=128)
    a, rest = p.parse_known_args(argv)
    line = "The ledger lists shipment {} as received at dock seven and signed by the night clerk. "
    text = "".join(line.format(i) for i in range(max(1, a.context // 18))) + "\nSummarise the ledger in one paragraph."
    print(f"[merc] bench: about {a.context} prompt tokens, {a.max_tokens} new tokens", file=sys.stderr, flush=True)
    r = subprocess.run([sys.executable, "-m", "merc_mlx.generate", "--max-tokens", str(a.max_tokens), *rest], input=text, text=True, stdout=subprocess.DEVNULL)
    raise SystemExit(r.returncode)


def _sysctl(name):
    r = subprocess.run(["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def _free_memory():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(out.split("page size of ")[1].split()[0])
    pages = {k.strip(): int(v.strip(" .")) for k, v in (l.split(":") for l in out.splitlines()[1:] if ":" in l)}
    return sum(pages.get(k, 0) for k in ("Pages free", "Pages inactive", "Pages speculative")) * page


def doctor(argv):
    argparse.ArgumentParser(prog="merc doctor").parse_args(argv)
    gib = lambda b: f"{b / 2**30:.1f} GiB"
    if sys.platform != "darwin":
        import mlx.core as mx

        info = mx.device_info()
        print(f"platform     {platform.platform()}")
        print(f"python       {sys.version.split()[0]} at {sys.executable}")
        print(f"mlx          {mx.__version__}, device {mx.default_device()}, {info.get('device_name', '')}")
        print(f"gpu memory   {gib(info.get('total_memory', 0))} total, {gib(info.get('free_memory', 0))} free")
        kv = tempfile.gettempdir()
        print(f"disk         {gib(shutil.disk_usage(kv).free)} free at {kv} (K/V file: about 20 KB per token)")
        return
    total = int(_sysctl("hw.memsize") or 0)
    print(f"macOS        {platform.mac_ver()[0]} ({platform.machine()})")
    print(f"chip         {_sysctl('machdep.cpu.brand_string')}")
    print(f"python       {sys.version.split()[0]} at {sys.executable}")
    print(f"memory       {gib(total)} total, {gib(_free_memory())} free or reclaimable")
    if total and total < 32 * 2**30:
        print("             warning: merc needs about 24 GiB; Macs under 32 GB will swap")
    try:
        import mlx.core as mx
        import mlx_lm

        from merc_mlx._source import SOURCE_COMMIT

        info = (getattr(mx, "device_info", None) or mx.metal.device_info)()
        ws = int(info.get("max_recommended_working_set_size", 0))
        print(f"mlx          {mx.__version__}, mlx_lm {mlx_lm.__version__}, merc source {SOURCE_COMMIT[:7]}")
        print(f"gpu limit    {gib(ws)} recommended working set, iogpu.wired_limit_mb={_sysctl('iogpu.wired_limit_mb')} (0 = macOS default)")
        mb = total // 2**20 - 6144
        if ws and ws < 25 * 2**30 and mb * 2**20 > ws:
            print("             merc peaks near 24 GiB of GPU memory. To raise the limit until the next reboot:")
            print(f"             sudo sysctl iogpu.wired_limit_mb={mb}")
    except ImportError as e:
        print(f"mlx          not importable: {e}")
    cc = subprocess.run(["cc", "--version"], capture_output=True).returncode if shutil.which("cc") else 1
    print(f"C compiler   {'ok' if cc == 0 else 'blocked: accept the Xcode license with sudo xcodebuild -license' if cc == 69 else 'missing: run xcode-select --install'}")
    try:
        from huggingface_hub import snapshot_download

        from merc_mlx.generate import MODEL, REVISION

        path = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
        print(f"model        {MODEL} at {path}")
    except Exception:
        print("model        not downloaded (merc chat downloads it, about 31 GB)")
    kv = tempfile.gettempdir()
    print(f"disk         {gib(shutil.disk_usage(kv).free)} free at {kv} (K/V file: about 20 KB per token, 19.8 GiB at 1M)")
    print(f"HF_HOME      {os.environ.get('HF_HOME', '~/.cache/huggingface')}")


COMMANDS = {"chat": chat, "verify": verify, "bench": bench, "doctor": doctor}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(USAGE)
        raise SystemExit(0 if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help") else 2)
    COMMANDS[sys.argv[1]](sys.argv[2:])


if __name__ == "__main__":
    main()
