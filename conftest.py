import datetime
import os

import pytest


@pytest.hookimpl(tryfirst=True)  # before pytest-reportlog's pytest_configure, which opens the file
def pytest_configure(config):
    """Prefix the report-log file name with the run's start time, so runs don't overwrite each other."""
    path = config.option.report_log
    if path:
        stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        head, tail = os.path.split(path)
        config.option.report_log = os.path.join(head, f"{stamp}_{tail}")
