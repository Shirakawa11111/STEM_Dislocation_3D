"""Cancellable background task runner with UI-thread callback dispatch."""

from __future__ import annotations

import dataclasses
import threading
from collections.abc import Callable
from typing import Generic, TypeVar

T = TypeVar("T")
Dispatch = Callable[[Callable[[], None]], None]
ProgressCallback = Callable[[float, str], None]


class TaskCancelled(RuntimeError):
    """Raised cooperatively when the user cancels a long-running task."""


@dataclasses.dataclass
class CancellationToken:
    """Thread-safe cooperative cancellation flag."""

    _event: threading.Event = dataclasses.field(default_factory=threading.Event)

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self.cancelled:
            raise TaskCancelled("operation cancelled")


class BackgroundTaskRunner(Generic[T]):
    """Run one task at a time and marshal callbacks through ``dispatch``."""

    def __init__(self, dispatch: Dispatch) -> None:
        self._dispatch = dispatch
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._token: CancellationToken | None = None

    @property
    def busy(self) -> bool:
        with self._lock:
            return bool(self._thread and self._thread.is_alive())

    def cancel(self) -> bool:
        with self._lock:
            if self._token is None:
                return False
            self._token.cancel()
            return True

    def submit(
        self,
        function: Callable[[CancellationToken, ProgressCallback], T],
        *,
        on_success: Callable[[T], None],
        on_error: Callable[[BaseException], None],
        on_progress: ProgressCallback | None = None,
    ) -> CancellationToken:
        with self._lock:
            if self._thread and self._thread.is_alive():
                raise RuntimeError("a background task is already running")
            token = CancellationToken()
            self._token = token

            def progress(value: float, message: str) -> None:
                if on_progress is not None:
                    bounded = min(1.0, max(0.0, float(value)))
                    self._dispatch(lambda: on_progress(bounded, message))

            def worker() -> None:
                try:
                    result = function(token, progress)
                except BaseException as exc:

                    def deliver_error(error: BaseException = exc) -> None:
                        on_error(error)

                    self._dispatch(deliver_error)
                else:

                    def deliver_success(value: T = result) -> None:
                        on_success(value)

                    self._dispatch(deliver_success)
                finally:
                    with self._lock:
                        self._token = None

            self._thread = threading.Thread(
                target=worker, name="stem3d-worker", daemon=True
            )
            self._thread.start()
            return token
