#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
if [ -d "$here/bench" ]; then def_src=$here/bench; else def_src=$(dirname "$here"); fi
SRC=${SRC:-$def_src}
PY=${PYTHON:-python3}
CORPUS=${CORPUS:?set CORPUS to a corpus.jsonl file, see REPRODUCE.md}
OUT=${OUT:-$PWD/longctx_bm}
N=${N:-3}
CONTEXTS=${CONTEXTS:-"32768 131072 409600"}
ARMS=${ARMS:-"A B V"}
HEADROOM_GB=${HEADROOM_GB:-12}
REPO_ID=mlx-community/Qwen4-35B-A3B-4bit-text
REVISION=a273992c21ffb7ce7fdfd67c360a6497d5bb364f

die() { echo "error: $*" >&2; exit 1; }

free_gb() { vm_stat | awk '/page size of/{ps=$8} /Pages (free|inactive|purgeable)/{gsub("\\.","",$NF); n+=$NF} END{printf "%d", n*ps/1073741824}'; }

need_gb() {
  case "$1:$2" in
    A:32768) e=36 ;; A:131072) e=40 ;; A:409600) e=48 ;;
    B:32768) e=24 ;; B:131072) e=28 ;; B:409600) e=36 ;;
    C:*) e=24 ;;
    V:32768|V:131072) e=24 ;; V:409600) e=32 ;;
    *) die "no free-memory entry for arm $1 at $2 tokens" ;;
  esac
  echo $((e + HEADROOM_GB))
}

arm_flags() {
  case "$1" in
    A) echo "--mode stock --wired-gib 24 --mem-limit-gb 80" ;;
    B) echo "--mode stock --ple-disk --mem-limit-gb 80" ;;
    C) echo "--mode ssdkv --ple-disk --pool-gib 3 --margin 2 --no-hist-prefetch --mem-limit-gb 36" ;;
    V) echo "--mode ssdkv --ple-disk --pool-gib auto --margin 2 --no-hist-prefetch --mem-limit-gb 36" ;;
    *) die "unknown arm $1" ;;
  esac
}

[ "$(uname -s)/$(uname -m)" = Darwin/arm64 ] || die "needs an Apple Silicon Mac"
command -v cc >/dev/null || die "cc not found: run xcode-select --install"
[ -f "$CORPUS" ] || die "corpus not found: $CORPUS"
missing=""
for f in bench.py ssdkv.py ple_disk.py mmapkv.py expertkv.py rd.c guard.sh bm_sum.py bm_rows.py; do
  [ -f "$SRC/$f" ] || missing="$missing $f"
done
[ -z "$missing" ] || die "missing from $SRC:$missing (set SRC to the directory holding bench.py and its modules)"
"$PY" -c "import mlx.core, mlx_lm.models.qwen4_exp" || die "$PY cannot import mlx and mlx_lm qwen4_exp, see REPRODUCE.md"
for T in $CONTEXTS; do for A in $ARMS; do need_gb "$A" "$T" >/dev/null; arm_flags "$A" >/dev/null; done; done

MODEL=${MODEL:-$("$PY" -c "from huggingface_hub import snapshot_download as s; print(s('$REPO_ID', revision='$REVISION'))")}
ls "$MODEL"/*.safetensors >/dev/null 2>&1 || die "no safetensors in $MODEL"

KV_ROOT=${KV_DIR:-${TMPDIR:-/tmp}}
ls "$OUT"/bm_*.jsonl >/dev/null 2>&1 && die "$OUT already holds bm_*.jsonl records, pick a new OUT"
mkdir -p "$OUT/logs" "$KV_ROOT"
disk_gb=$(df -k "$KV_ROOT" | awk 'NR==2{printf "%d", $4/1048576}')
[ "$disk_gb" -ge 10 ] || die "only $disk_gb GB free on the K/V disk ($KV_ROOT), need 10"

echo "mac: $(sysctl -n machdep.cpu.brand_string), $(( $(sysctl -n hw.memsize) / 1073741824 )) GiB, macOS $(sw_vers -productVersion)"
echo "free now: $(free_gb) GB, headroom $HEADROOM_GB GB, K/V dir $KV_ROOT ($disk_gb GB free)"
echo "model: $MODEL"
echo "corpus: $CORPUS ($(wc -l < "$CORPUS" | tr -d ' ') documents)"
echo "contexts: $CONTEXTS, arms: $ARMS, n=$N, out: $OUT"
"$PY" -c "from importlib.metadata import version as v; print('mlx', v('mlx'), 'mlx-lm', v('mlx-lm'))"

: > "$OUT/not_run.txt"
for T in $CONTEXTS; do
  L=$((T / 1024))k
  for R in $(seq 1 "$N"); do
    for A in $ARMS; do
      need=$(need_gb "$A" "$T")
      f=$(free_gb)
      if [ "$f" -lt "$need" ]; then
        echo "$L arm $A run $R: not run (free $f GB, needs $need)" | tee -a "$OUT/not_run.txt"
        continue
      fi
      echo "$L arm $A run $R: start $(date '+%H:%M:%S'), free $f GB"
      kv=()
      [ -n "${KV_DIR:-}" ] && kv=(--kv-dir "$KV_DIR")
      rc=0
      FLOOR_GB=$HEADROOM_GB "$SRC/guard.sh" "$PY" "$SRC/bench.py" --model "$MODEL" --corpus "$CORPUS" \
        $(arm_flags "$A") --tokens "$T" --decode 256 --prefill-step 8192 --min-free-gb "$need" \
        ${kv[@]+"${kv[@]}"} --out "$OUT/bm_$L.jsonl" > "$OUT/logs/${L}_${A}_$R.log" 2>&1 || rc=$?
      if [ "$rc" -ne 0 ]; then
        echo "$L arm $A run $R: failed rc=$rc, see $OUT/logs/${L}_${A}_$R.log" | tee -a "$OUT/not_run.txt"
      fi
    done
  done
done

shopt -s nullglob
files=("$OUT"/bm_*.jsonl)
[ ${#files[@]} -gt 0 ] || die "no records written"

echo
echo "== cells: median [min, max] over runs =="
"$PY" "$SRC/bm_sum.py" "${files[@]}"
"$PY" "$SRC/bm_rows.py" "${files[@]}" > "$OUT/rows.jsonl"

echo
echo "== token identity (md5 of the generated ids, every run at a context) =="
"$PY" - "${files[@]}" <<'PY'
import hashlib, json, sys

by = {}
for f in sys.argv[1:]:
    for line in open(f):
        r = json.loads(line)
        by.setdefault(r["tokens"], []).append(r)
for T, rs in sorted(by.items()):
    arm = lambda r: ("V" if "poolauto" in r["mode"] else "C") if r["mode"].startswith("ssdkv") else ("B" if "ple_disk" in r["mode"] else "A")
    md5 = [hashlib.md5(json.dumps(r["ids"]).encode()).hexdigest() for r in rs]
    ref = rs[0]["ids"]
    bad = []
    for r in rs:
        d = next((i for i, (x, y) in enumerate(zip(ref, r["ids"])) if x != y), None)
        if d is None and len(r["ids"]) != len(ref):
            d = min(len(r["ids"]), len(ref))
        if d is not None:
            bad.append(f"{arm(r)} diverges at token {d}")
    arms = "".join(sorted({arm(r) for r in rs}))
    pos = sorted({r["needle_pos"] for r in rs})
    print(f"{T:,} prompt tokens: {len(rs)} runs (arms {arms}), {len(rs[0]['ids'])} generated, needle at {pos}, "
          f"{len(set(md5))} distinct md5 {sorted(set(md5))}, identical: " + ("yes" if not bad else "no (" + "; ".join(bad) + ")"))
PY

echo
if [ -s "$OUT/not_run.txt" ]; then
  echo "== not run or failed =="
  cat "$OUT/not_run.txt"
fi
echo "records: ${files[*]}"
echo "shareable rows (no text, md5 only): $OUT/rows.jsonl"
