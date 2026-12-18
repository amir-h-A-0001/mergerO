from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable

from .models import ProgressCallback


class GuiTaskRunner:
    """Runs dataset mutations off the UI thread with throttled progress updates."""

    def __init__(self, max_workers: int = 1) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max_workers)

    def submit(
        self,
        fn: Callable[..., Any],
        *args: Any,
        on_progress: ProgressCallback | None = None,
        on_done: Callable[[Any], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
        **kwargs: Any,
    ) -> Future:
        def _task() -> Any:
            try:
                if on_progress is not None and "progress" not in kwargs:
                    kwargs["progress"] = on_progress
                result = fn(*args, **kwargs)
                if on_done:
                    on_done(result)
                return result
            except Exception as exc:
                if on_error:
                    on_error(exc)
                raise

        return self._pool.submit(_task)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False)