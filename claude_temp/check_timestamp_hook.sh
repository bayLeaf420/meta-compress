#!/usr/bin/env bash
# Check the conftest timestamp hook: run one small test file, then count the lines of the
# newest report log that carry "timestamp", per $report_type.
# Expected: TestReport and CollectReport lines all have it (missing 0); SessionStart and
# SessionFinish never do (pytest-reportlog writes those without calling the hook).
cd "$(dirname "$0")/.." || exit 1
.venv/bin/pytest -v tests/model/tuneable/test_sampling.py > /dev/null
.venv/bin/python - <<'EOF'
import collections, glob, json
path = sorted(glob.glob("logs/test_logs/2*_results.jsonl"))[-1]
counts = collections.defaultdict(lambda: [0, 0])  # type -> [with timestamp, without]
for line in open(path):
    d = json.loads(line)
    counts[d["$report_type"]][0 if "timestamp" in d else 1] += 1
print(path)
for t, (yes, no) in sorted(counts.items()):
    print(f"{t}: with {yes}, missing {no}")
print("example:", next(json.loads(l)["timestamp"] for l in open(path) if "timestamp" in l))
EOF
