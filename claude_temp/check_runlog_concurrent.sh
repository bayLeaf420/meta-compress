#!/usr/bin/env bash
# Check conftest RunLog under concurrency: start two pytest sessions at once, then inspect the
# lines they appended to logs/test_logs/runs.jsonl.
# Expected: 2 run_ids; every new line parses and has run_id + timestamp; each run_id has exactly
# 1 SessionStart and 1 SessionFinish (exitstatus 0); "interleaved: True" shows the runs overlapped.
cd "$(dirname "$0")/.." || exit 1
LOG=logs/test_logs/runs.jsonl
BEFORE=$(cat "$LOG" 2>/dev/null | wc -l)
.venv/bin/pytest -v tests/model/tuneable > /dev/null &
.venv/bin/pytest -v tests/model/tuneable > /dev/null &
wait
BEFORE=$BEFORE .venv/bin/python - <<'EOF'
import collections, json, os
lines = open("logs/test_logs/runs.jsonl").read().splitlines()[int(os.environ["BEFORE"]):]
recs = [json.loads(l) for l in lines]  # raises on any torn line
print("new lines:", len(recs))
print("all have run_id and timestamp:", all("run_id" in r and "timestamp" in r for r in recs))
ids = [r["run_id"] for r in recs]
print("interleaved:", ids != sorted(ids, key=ids.index))  # not grouped as one block per run
for rid in dict.fromkeys(ids):
    c = collections.Counter(r["$report_type"] for r in recs if r["run_id"] == rid)
    finish = [r["exitstatus"] for r in recs if r["run_id"] == rid and r["$report_type"] == "SessionFinish"]
    print(rid, dict(sorted(c.items())), "exitstatus", finish)
EOF
