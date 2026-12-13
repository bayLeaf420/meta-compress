#!/usr/bin/env bash
# Check conftest RunLog writes one JSON line per run: start two pytest sessions at once, then
# inspect the lines they appended to logs/test_logs/runs.jsonl.
# Expected: "new lines: 2"; each line has keys [records, run_id, timestamp]; no record carries its
# own "timestamp"; each run has 1 SessionStart and 1 SessionFinish with exitstatus 0.
cd "$(dirname "$0")/.." || exit 1
LOG=logs/test_logs/runs.jsonl
BEFORE=$(cat "$LOG" 2>/dev/null | wc -l)
.venv/bin/pytest -v tests/model/tuneable > /dev/null &
.venv/bin/pytest -v tests/model/tuneable > /dev/null &
wait
BEFORE=$BEFORE .venv/bin/python - <<'EOF'
import collections, json, os
lines = open("logs/test_logs/runs.jsonl").read().splitlines()[int(os.environ["BEFORE"]):]
print("new lines:", len(lines))
for line in lines:
    run = json.loads(line)  # raises on a torn line
    recs = run["records"]
    c = collections.Counter(r["$report_type"] for r in recs)
    print(run["run_id"], run["timestamp"], "keys", sorted(run))
    print("  records:", dict(sorted(c.items())), "| any record timestamp:", any("timestamp" in r for r in recs),
          "| exitstatus", [r["exitstatus"] for r in recs if r["$report_type"] == "SessionFinish"])
EOF
