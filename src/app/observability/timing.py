"""Elapsed-time marks for one request, such as retrieval done and time to first token."""

import time


class StageClock:
    """Record how many milliseconds after the clock started each named stage was reached."""

    def __init__(self) -> None:
        """Start the clock now."""
        self._started = time.perf_counter()
        self._marks: dict[str, float] = {}

    def mark(self, stage: str) -> None:
        """Record the elapsed time for a stage. Only the first mark for a stage is kept."""
        if stage not in self._marks:
            self._marks[stage] = round((time.perf_counter() - self._started) * 1000, 2)

    def elapsed_ms(self, stage: str) -> float | None:
        """Return the milliseconds recorded for a stage, or None if it was never reached."""
        return self._marks.get(stage)
