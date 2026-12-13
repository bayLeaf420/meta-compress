#!/usr/bin/env bash
# Check that pytest no longer writes per-run report-log files, while RunLog still appends to runs.jsonl.
# Expected: "new dated files: 0", "new runs.jsonl lines: >0", last line's $report_type SessionFinish, exitstatus 0.
cd "$(dirname "$0")/.." || exit 1
FILES_BEFORE=$(ls logs/test_logs | wc -l)
LINES_BEFORE=$(wc -l < logs/test_logs/runs.jsonl)
.venv/bin/pytest -v tests/model/tuneable/test_sampling.py | tail -2
echo "new dated files: $(( $(ls logs/test_logs | wc -l) - FILES_BEFORE ))"
echo "new runs.jsonl lines: $(( $(wc -l < logs/test_logs/runs.jsonl) - LINES_BEFORE ))"
tail -1 logs/test_logs/runs.jsonl
