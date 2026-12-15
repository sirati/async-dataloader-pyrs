"""Reusable bounded asynchronous preparation pool and Rust data-loader client.

The Rust core owns worker scheduling, bounded queues, claim ordering, finite
plan counts, persistent workers, cancellation, failure propagation, and the GIL
boundary. The Python facade maps caller keys to opaque Rust registration IDs.

A key's producer is either a Python callable (with optional ``count`` and
``persistent`` worker reuse via ``cancel`` / ``reset``) or a :class:`RustLoader`
running either as a local child process (``backend="local"``) or over the
loader-bridge socket (``backend="bridge"``).

:func:`cpu_executor` exposes the ``"async_ready_pool.cpu.v1"`` PyCapsule for
synchronous native CPU task groups over persistent pool workers.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable, Hashable, Iterable, Mapping

from ._native import (
    DEFAULT_SOCKET,
    METADATA,
    RESUME_STATE,
    RustPreloader,
    SessionEnded,
    cpu_executor,
)

Producer = Callable[[], Any]


@dataclass(frozen=True)
class RustLoader:
    """A Rust loader as a key's producer: loader name, typed parameters,
    inputs as ``"<root>"`` or ``"<root>/<path>"``, optional resume bytes, and
    whether items are generated on request."""

    loader: str
    params: Mapping[str, Any] = field(default_factory=dict)
    files: tuple[str, ...] = ()
    resume: bytes | None = None
    on_request: bool = False


@dataclass(frozen=True)
class PoolConfig:
    """One caller-owned producer, its bounded ready depth, and optional finite count."""

    key: Hashable
    producer: Producer | RustLoader
    ready_depth: int
    count: int | None = None


class AsyncReadyPool:
    """Keyed facade over :class:`RustPreloader`.

    ``configs`` contains :class:`PoolConfig` values. Python producers run on
    Rust worker threads with the GIL acquired only for callback invocation and
    released while waiting or joining. Each Rust loader named in ``configs``
    gets one session with ``workers`` producer threads shared across its keys.

    Set ``persistent=True`` for callback pools whose finite registrations are
    reused across plans via :meth:`cancel` and :meth:`reset`.

    For ``backend="local"``: ``programs`` maps a loader name to its binary,
    ``roots`` maps data root names to directories, and ``max_shared_bytes``
    caps each session's shared memory.
    """

    def __init__(
        self,
        configs: Iterable[PoolConfig],
        workers: int = 1,
        *,
        persistent: bool = False,
        backend: str | None = None,
        socket: str | None = None,
        programs: Mapping[str, str] | None = None,
        roots: Mapping[str, str] | None = None,
        max_shared_bytes: int | None = None,
    ) -> None:
        config_list = list(configs)
        if not config_list:
            raise ValueError("at least one pool config is required")
        if workers < 1:
            raise ValueError("workers must be >= 1")
        self._keys: dict[Hashable, tuple[RustPreloader, int]] = {}
        self._impls: list[RustPreloader] = []
        self._producers: dict[int, Producer] = {}
        self._persistent = persistent
        callbacks: RustPreloader | None = None
        sessions: dict[str, RustPreloader] = {}

        def dispatch(registration: int) -> Any:
            return self._producers[registration]()

        try:
            for config in config_list:
                if config.key in self._keys:
                    raise ValueError(f"duplicate pool key: {config.key!r}")
                producer = config.producer
                if isinstance(producer, RustLoader):
                    if persistent:
                        raise ValueError(
                            "persistent workers are only supported for Python callback producers"
                        )
                    if config.count is not None:
                        raise ValueError(
                            "count is only supported for Python callback producers"
                        )
                    impl = sessions.get(producer.loader)
                    if impl is None:
                        local: dict[str, Any] = {}
                        if (backend or _env_backend()) == "local":
                            program = (programs or {}).get(producer.loader)
                            if program is None:
                                raise ValueError(
                                    f"backend 'local' needs programs[{producer.loader!r}]"
                                )
                            local = {
                                "program": program,
                                "roots": list((roots or {}).items()),
                                "max_shared_bytes": max_shared_bytes,
                            }
                        impl = RustPreloader(
                            None,
                            workers,
                            loader=producer.loader,
                            backend=backend,
                            socket=socket,
                            **local,
                        )
                        sessions[producer.loader] = impl
                        self._impls.append(impl)
                    registration = impl.register(
                        config.ready_depth,
                        dict(producer.params),
                        list(producer.files),
                        resume=producer.resume,
                        on_request=producer.on_request,
                    )
                else:
                    if callbacks is None:
                        callbacks = RustPreloader(dispatch, workers, persistent)
                        self._impls.append(callbacks)
                    impl = callbacks
                    registration = impl.register(config.ready_depth, count=config.count)
                    self._producers[registration] = producer
                self._keys[config.key] = (impl, registration)
        except BaseException:
            self.close()
            raise

    def start(self) -> "AsyncReadyPool":
        for impl in self._impls:
            impl.start()
        return self

    def get(self, key: Hashable) -> Any:
        try:
            impl, registration = self._keys[key]
        except KeyError as exc:
            raise KeyError(f"unknown pool key: {key!r}") from exc
        return impl.get(registration)

    def request(self, key: Hashable, params: Mapping[str, Any] | None = None) -> None:
        """Ask a key filled on request for its next item."""
        try:
            impl, registration = self._keys[key]
        except KeyError as exc:
            raise KeyError(f"unknown pool key: {key!r}") from exc
        impl.request(registration, dict(params) if params is not None else None)

    def metadata(self, key: Hashable) -> bytes | None:
        """Return registration-level source metadata bytes for ``key``, or ``None``."""
        try:
            impl, registration = self._keys[key]
        except KeyError as exc:
            raise KeyError(f"unknown pool key: {key!r}") from exc
        return impl.source_metadata(registration)

    def source_metadata(self, key: Hashable) -> bytes | None:
        """Alias for :meth:`metadata`."""
        return self.metadata(key)

    def request_params(self, key: Hashable) -> dict[str, str]:
        """Return the request parameter schema for a Rust loader key."""
        try:
            impl, registration = self._keys[key]
        except KeyError as exc:
            raise KeyError(f"unknown pool key: {key!r}") from exc
        return impl.request_params(registration)

    def cancel(self, key: Hashable) -> None:
        """Discard pending values after waiting for this registration's callbacks."""
        try:
            impl, registration = self._keys[key]
        except KeyError as exc:
            raise KeyError(f"unknown pool key: {key!r}") from exc
        impl.cancel(registration)

    def reset(self, config: PoolConfig) -> None:
        """Replace one callback plan while retaining its persistent workers."""
        if not self._persistent:
            raise ValueError("reset requires persistent workers")
        if isinstance(config.producer, RustLoader):
            raise ValueError("reset is only supported for Python callback producers")
        if config.ready_depth < 1:
            raise ValueError("ready_depth must be positive")
        try:
            impl, registration = self._keys[config.key]
        except KeyError as exc:
            raise KeyError(f"unknown pool key: {config.key!r}") from exc
        impl.cancel(registration)
        self._producers[registration] = config.producer
        impl.rearm(registration, config.ready_depth, config.count)

    def ready_counts(self) -> dict[Hashable, int]:
        counts = {id(impl): dict(impl.ready_counts()) for impl in self._impls}
        return {
            key: counts[id(impl)].get(registration, 0)
            for key, (impl, registration) in self._keys.items()
        }

    def close(self) -> None:
        for impl in getattr(self, "_impls", []):
            impl.close()

    def __enter__(self) -> "AsyncReadyPool":
        return self.start()

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def _env_backend() -> str:
    return os.environ.get("ASYNC_READY_POOL_BACKEND") or "local"


__all__ = [
    "AsyncReadyPool",
    "DEFAULT_SOCKET",
    "METADATA",
    "PoolConfig",
    "Producer",
    "RESUME_STATE",
    "RustLoader",
    "RustPreloader",
    "SessionEnded",
    "cpu_executor",
]
