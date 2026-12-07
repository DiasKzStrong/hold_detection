"""Shared test settings."""

import pytest

from hold_detection.perception.sam3_server import SERVER_ENV


@pytest.fixture(autouse=True)
def no_running_sam3_server(monkeypatch):
    """
    Keep tests away from a SAM 3 server configured in the environment, such as the Docker image's.

    Args:
        monkeypatch (pytest.MonkeyPatch): the pytest environment patcher.

    Returns:
        None
    """
    monkeypatch.delenv(SERVER_ENV, raising=False)
