import datetime
import fcntl
import json
import os

import pytest

RUN_LOG = "logs/test_logs/runs.jsonl"  # shared by all runs, relative to the repo root


def pytest_configure(config):
    """Register RunLog, which appends this run's records to the shared run log."""
    if not hasattr(config, "workerinput"):
        config.pluginmanager.register(RunLog(config, config.rootpath / RUN_LOG))


# adapted from pytest-reportlog/src/pytest_reportlog/plugin.py (ReportLogPlugin, v1.0.0):
# collects the run's records in memory and appends them at session end to one shared file, as a single
# JSON line {run_id, timestamp, records} per run, under a lock; dropped compression, the exclude-logs
# option and the subtests workaround, and replaced cleanup_unserializable with json.dumps(default=str).
class RunLog:
    """Collect pytest session events, then append them as one JSON line per run to a shared file."""

    def __init__(self, config, log_path):
        self._config = config
        self._log_path = log_path
        start = datetime.datetime.now()
        self.run_id = f"{start:%Y-%m-%d_%H-%M-%S}_{os.getpid()}"
        self._run = {"run_id": self.run_id, "timestamp": start.isoformat(timespec="seconds"), "records": []}
        log_path.parent.mkdir(parents=True, exist_ok=True)

    def _write_json_data(self, data):
        self._run["records"].append(data)  # kept reportlog's name; the run is written once, in pytest_sessionfinish

    def pytest_sessionstart(self):
        data = {"pytest_version": pytest.__version__, "$report_type": "SessionStart"}
        self._write_json_data(data)

    def pytest_sessionfinish(self, exitstatus):
        data = {"exitstatus": exitstatus, "$report_type": "SessionFinish"}
        self._write_json_data(data)
        json_data = json.dumps(self._run, default=str)
        with open(self._log_path, "a", encoding="UTF-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)  # exclusive lock, so concurrent runs never tear each other's lines
            f.write(json_data + "\n")

    def pytest_runtest_logreport(self, report):
        data = self._config.hook.pytest_report_to_serializable(config=self._config, report=report)
        self._write_json_data(data)

    def pytest_warning_recorded(self, warning_message, when, nodeid, location):
        data = {
            "category": (
                warning_message.category.__name__ if warning_message.category else None
            ),
            "filename": warning_message.filename,
            "lineno": warning_message.lineno,
            "message": warning_message.message,
        }
        extra_data = {
            "$report_type": "WarningMessage",
            "when": when,
            "location": location,
        }
        data.update(extra_data)
        self._write_json_data(data)

    def pytest_collectreport(self, report):
        data = self._config.hook.pytest_report_to_serializable(config=self._config, report=report)
        self._write_json_data(data)

    def pytest_terminal_summary(self, terminalreporter):
        terminalreporter.write_sep("-", f"run_id {self.run_id} appended to {self._log_path}")
