#!/bin/bash
# margin_check.sh — robust driver-half-(a) margin probe for A1 staged graphs.
# Usage: margin_check.sh <spec.json>...  (parses LAST stdout line; ONNX loader
# occasionally leaks non-JSON lines to stdout, which broke naive piping)
cd /home/sk/session-root/work/jcode/sync-wt
for s in "$@"; do
  q=$(python3 -c "import json;print(json.load(open('$s'))['query'])")
  g=$(python3 -c "import json;print(json.load(open('$s'))['graph'])")
  ./target/selfdev/stale_rank --corpus="$g" --query="$q" --limit=10 > /tmp/mc.out 2>/tmp/mc.err
  rc=$?
  if [ $rc -ne 0 ]; then echo "$s => STALE_FAIL rc=$rc: $(tail -c 300 /tmp/mc.err)"; continue; fi
  tail -n 1 /tmp/mc.out | python3 -c "
import json,sys
d=json.load(sys.stdin)['ranked']
m=(d[0]['score']-d[1]['score']) if len(d)>=2 else None
flag='CONFUSABLE' if (m is not None and m < 0.0012) else 'WIDE'
print('$s => %s n=%d margin=%.6f top=%s' % (flag, len(d), m if m is not None else -1, [x['id'] for x in d[:3]]))
"
done
