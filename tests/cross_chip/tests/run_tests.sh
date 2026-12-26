#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Light tests for the cross_chip check (CPU only, stdlib Python; mock servers on
# OS-picked ports). Each case runs client.py against a mock server and checks the
# exit code of compare.py. Prints one line per case; exit 0 = all as expected.
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd); T=$(mktemp -d); fails=0; : > "$T/pids"
python3 "$HERE/make_prompts.py" --out "$T/prompts_full.jsonl" > /dev/null
python3 - "$T/prompts_full.jsonl" "$T/prompts.jsonl" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
keep = [r for r in rows if r["id"] < "r0012"] + [r for r in rows if r["alone"] and r["id"] >= "r0012"]
for r in keep:
    r["max_tokens"] = min(r["max_tokens"], 40)
open(sys.argv[2], "w").write("".join(json.dumps(r) + "\n" for r in keep))
PY
start() {  # $1 mode -> prints base url
  python3 "$HERE/tests/mock_server.py" "$1" > "$T/port_$1" & echo $! >> "$T/pids"
  for i in $(seq 50); do [ -s "$T/port_$1" ] && break; sleep 0.1; done
  echo "http://127.0.0.1:$(head -1 "$T/port_$1")"; }
expect() {  # name, want_rc, cmd...
  local n=$1 w=$2; shift 2; "$@" > "$T/$n.txt" 2>&1; local rc=$?
  if [ $rc = "$w" ]; then echo "ok    $n (rc $rc)"; else echo "WRONG $n: rc $rc, want $w ($(tail -1 "$T/$n.txt"))"; fails=$((fails+1)); fi; }
E=$(start exact); D=$(start default); X=$(start exact_drop_lp)
CL="python3 $HERE/client.py --model dsv41"; CMP="python3 $HERE/compare.py"
$CL --base-url "$E" tokenize --prompts "$T/prompts.jsonl" --out "$T/ids.jsonl" > /dev/null 2>&1 || { echo "WRONG tokenize"; fails=$((fails+1)); }
read NA TA < <(python3 -c "import json,sys;r=[json.loads(l) for l in open(sys.argv[1])];print(len(r),sum(x['max_tokens'] for x in r))" "$T/ids.jsonl")
read NL TL < <(python3 -c "import json,sys;r=[json.loads(l) for l in open(sys.argv[1]) if json.loads(l).get('alone')];print(len(r),sum(x['max_tokens'] for x in r))" "$T/ids.jsonl")
for o in fixed shuffle:7 reverse; do $CL --base-url "$E" gen --ids "$T/ids.jsonl" --out "$T/e_${o%%:*}.jsonl.gz" --concurrency 8 --order $o > /dev/null 2>&1; done
$CL --base-url "$E" gen --ids "$T/ids.jsonl" --out "$T/e_alone.jsonl.gz" --concurrency 1 --alone > /dev/null 2>&1
$CL --base-url "$E" replay --run "$T/e_fixed.jsonl.gz" --out "$T/e_replay.jsonl.gz" --concurrency 4 > /dev/null 2>&1
$CL --base-url "$D" gen --ids "$T/ids.jsonl" --out "$T/d_fixed.jsonl.gz" --concurrency 8 > /dev/null 2>&1
$CL --base-url "$X" gen --ids "$T/ids.jsonl" --out "$T/x_fixed.jsonl.gz" --concurrency 8 > /dev/null 2>&1
A="--expect-requests $NA --expect-tokens $TA"
expect exact_shuffle   0 $CMP "$T/e_fixed.jsonl.gz" "$T/e_shuffle.jsonl.gz" $A
expect exact_reverse   0 $CMP "$T/e_fixed.jsonl.gz" "$T/e_reverse.jsonl.gz" $A
expect exact_alone     0 $CMP "$T/e_fixed.jsonl.gz" "$T/e_alone.jsonl.gz" --expect-requests $NL --expect-tokens $TL --subset-ok
expect exact_replay    0 $CMP "$T/e_fixed.jsonl.gz" "$T/e_replay.jsonl.gz" $A
expect planted_route   1 $CMP "$T/e_fixed.jsonl.gz" "$T/d_fixed.jsonl.gz" $A
expect planted_null_lp 1 $CMP "$T/e_fixed.jsonl.gz" "$T/x_fixed.jsonl.gz" $A
expect neg_control     0 $CMP "$T/e_fixed.jsonl.gz" "$T/d_fixed.jsonl.gz" $A --expect-diff
expect wrong_count     1 $CMP "$T/e_fixed.jsonl.gz" "$T/e_shuffle.jsonl.gz" --expect-requests $((NA+1)) --expect-tokens $TA
: > "$T/empty.jsonl"
expect empty_files     1 $CMP "$T/empty.jsonl" "$T/empty.jsonl" --expect-requests 260 --expect-tokens 180496
kill $(cat "$T/pids") 2>/dev/null; wait 2>/dev/null
echo "cases wrong: $fails"; [ $fails = 0 ] && rm -rf "$T"; exit $fails
