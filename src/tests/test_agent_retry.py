from agents.middleware.retry import RetryPolicy

POLICY = RetryPolicy(max_attempts=4, initial_seconds=0.5, max_seconds=3.0)
"""Tests for the shared retry rules."""


def test_backoff_doubles_and_is_capped() -> None:
    """Waits grow 0.5, 1, 2, then stop at the cap."""
    assert [POLICY.backoff_seconds(n) for n in (1, 2, 3, 4)] == [0.5, 1.0, 2.0, 3.0]
