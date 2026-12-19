"""Shared pytest fixtures.

Course topic: software testing of the NLP system (test isolation).
"""

from __future__ import annotations

from typing import Iterator

import pytest


@pytest.fixture(autouse=True)
def _reset_cuda_fallback() -> Iterator[None]:
    """A test that simulates a CUDA failure switches CUDA off process-wide (``hw.recover_from_cuda_failure``,
    P-G5): switch it back on and forget the registered components after every test."""
    yield
    from chatbot import hw

    hw._reset_cuda_fallback()
