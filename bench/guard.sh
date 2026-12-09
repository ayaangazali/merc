#!/usr/bin/env bash
FLOOR_GB=${FLOOR_GB:-10}
"$@" &
p=$!
free_gb() { vm_stat | awk '/page size of/{ps=$8} /Pages (free|inactive|purgeable)/{gsub("\\.","",$NF); n+=$NF} END{printf "%d", n*ps/1073741824}'; }
while kill -0 $p 2>/dev/null; do
  f=$(free_gb)
  if [ "$f" -lt "$FLOOR_GB" ]; then
    echo "guard: free memory ${f} GB < ${FLOOR_GB} GB, killing $p" >&2
    kill $p; sleep 5; kill -9 $p 2>/dev/null
    exit 99
  fi
  sleep 2
done
wait $p
