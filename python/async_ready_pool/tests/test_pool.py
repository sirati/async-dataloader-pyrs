from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from async_ready_pool import (
    METADATA,
    RESUME_STATE,
    AsyncReadyPool,
    PoolConfig,
    RustLoader,
    RustPreloader,
    SessionEnded,
    cpu_executor,
)


def _find_echo_loader() -> Path | None:
    env = os.environ.get("ASYNC_DATA_LOADER_ECHO_BIN")
    if env:
        p = Path(env)
        if p.is_file():
            return p
    here = Path(__file__).resolve()
    for parent in here.parents:
        for profile in ("release", "debug"):
            cand = parent / "target" / profile / "examples" / "echo_loader"
            if cand.is_file():
                return cand
    return None


def test_fills_and_returns_each_registration() -> None:
    values = iter(range(20))
    with AsyncReadyPool(
        [PoolConfig("numbers", lambda: next(values), 2)], workers=2
    ) as pool:
        deadline = time.monotonic() + 2
        while pool.ready_counts()["numbers"] < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert pool.ready_counts()["numbers"] == 2
        assert {pool.get("numbers") for _ in range(4)} == {0, 1, 2, 3}


def test_failure_is_scoped_to_one_registration() -> None:
    def broken() -> object:
        raise RuntimeError("source broken")

    with AsyncReadyPool(
        [
            PoolConfig("broken", broken, 1),
            PoolConfig("healthy", lambda: "ok", 1),
        ],
        workers=2,
    ) as pool:
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                pool.get("broken")
            except RuntimeError as error:
                assert "source broken" in str(error)
                break
        else:
            pytest.fail("producer failure was not surfaced")
        assert pool.get("healthy") == "ok"


def test_finite_plan_does_not_overproduce_or_poison_tail() -> None:
    draws = iter(range(5))
    with AsyncReadyPool([PoolConfig("plan", lambda: next(draws), 2, count=5)]) as pool:
        assert [pool.get("plan") for _ in range(5)] == list(range(5))
        with pytest.raises(StopIteration):
            pool.get("plan")


def test_empty_plan_is_exhausted() -> None:
    def unexpected() -> int:
        raise AssertionError("empty plan called producer")

    with AsyncReadyPool([PoolConfig("empty", unexpected, 2, count=0)]) as pool:
        with pytest.raises(StopIteration):
            pool.get("empty")


def test_persistent_workers_rearm_and_reset() -> None:
    tids: list[int] = []

    def make_producer(items: list[int]):
        it = iter(items)

        def _produce() -> int:
            tids.append(threading.get_ident())
            return next(it)

        return _produce

    with AsyncReadyPool(
        [PoolConfig("plan", make_producer([10, 11]), 2, count=2)],
        workers=1,
        persistent=True,
    ) as pool:
        assert [pool.get("plan"), pool.get("plan")] == [10, 11]
        with pytest.raises(StopIteration):
            pool.get("plan")
        pool.reset(PoolConfig("plan", make_producer([20, 21, 22]), 2, count=3))
        assert [pool.get("plan") for _ in range(3)] == [20, 21, 22]
        with pytest.raises(StopIteration):
            pool.get("plan")
    assert len(tids) == 5
    assert len(set(tids)) == 1


def test_preloader_positional_persistent_and_count_compat() -> None:
    items = iter([100, 101, 200])
    p = RustPreloader(lambda _reg: next(items), 1, True)
    reg = p.register(2, 2)
    p.start()
    assert p.get(reg) == 100
    assert p.get(reg) == 101
    with pytest.raises(StopIteration):
        p.get(reg)
    p.cancel(reg)
    p.rearm(reg, 1, 1)
    assert p.get(reg) == 200
    with pytest.raises(StopIteration):
        p.get(reg)
    p.close()


def test_close_wakes_waiting_consumer() -> None:
    entered = threading.Event()
    release = threading.Event()

    def produce() -> int:
        entered.set()
        assert release.wait(3)
        return 1

    pool = AsyncReadyPool([PoolConfig("plan", produce, 1)]).start()
    assert entered.wait(3)
    with ThreadPoolExecutor(2) as executor:
        get_result = executor.submit(pool.get, "plan")
        close_result = executor.submit(pool.close)
        release.set()
        close_result.result(3)
        try:
            assert get_result.result(3) == 1
        except RuntimeError as error:
            assert "clos" in str(error)


def test_abandoned_pool_does_not_deadlock_under_gil() -> None:
    code = """
import time, gc
from async_ready_pool import AsyncReadyPool, PoolConfig
pool = AsyncReadyPool([PoolConfig("a", lambda: time.sleep(.02), 1)]).start()
del pool
gc.collect()
print("collected")
"""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=5,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert "collected" in result.stdout


def test_cpu_executor_capsule_abi() -> None:
    cap = cpu_executor(4)
    pyapi = ctypes.pythonapi
    pyapi.PyCapsule_IsValid.argtypes = [ctypes.py_object, ctypes.c_char_p]
    pyapi.PyCapsule_IsValid.restype = ctypes.c_int
    pyapi.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    pyapi.PyCapsule_GetPointer.restype = ctypes.c_void_p

    capsule_name = b"async_ready_pool.cpu.v1"
    assert pyapi.PyCapsule_IsValid(cap, capsule_name) == 1
    ptr = pyapi.PyCapsule_GetPointer(cap, capsule_name)
    assert ptr

    CALLBACK = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t)
    RUN_FN = ctypes.CFUNCTYPE(
        ctypes.c_int, ctypes.c_void_p, CALLBACK, ctypes.c_void_p, ctypes.c_size_t
    )

    class AsyncReadyCpuV1(ctypes.Structure):
        _fields_ = [
            ("version", ctypes.c_uint64),
            ("workers", ctypes.c_size_t),
            ("context", ctypes.c_void_p),
            ("run", RUN_FN),
        ]

    api = AsyncReadyCpuV1.from_address(ptr)
    assert api.version == 1
    assert 1 <= api.workers <= 4

    count = 32
    slots = (ctypes.c_int * count)()

    @CALLBACK
    def fill(ctx: int, idx: int) -> int:
        arr = ctypes.cast(ctx, ctypes.POINTER(ctypes.c_int))
        arr[idx] = int(idx) * 3 + 1
        return 0

    rc = api.run(api.context, fill, ctypes.cast(slots, ctypes.c_void_p), count)
    assert rc == 0
    assert [slots[i] for i in range(count)] == [i * 3 + 1 for i in range(count)]

    with pytest.raises(ValueError):
        cpu_executor(0)


def test_loader_backends_are_checked(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="needs program"):
        RustPreloader(None, 1, loader="tokens", backend="local")
    with pytest.raises(ValueError, match="unknown backend"):
        RustPreloader(None, 1, loader="tokens", backend="elsewhere")
    with pytest.raises(ValueError, match='for backend="local"'):
        RustPreloader(None, 1, loader="tokens", backend="bridge", program="/bin/true")
    with pytest.raises(SessionEnded):
        RustPreloader(
            None, 1, loader="tokens", backend="bridge", socket=str(tmp_path / "none")
        )
    with pytest.raises(ValueError, match="programs"):
        AsyncReadyPool([PoolConfig("k", RustLoader("tokens"), 1)], backend="local")
    with pytest.raises(ValueError, match="either a producer or a loader"):
        RustPreloader(lambda _id: 1, 1, loader="tokens")
    with pytest.raises(ValueError, match="for loaders"):
        RustPreloader(lambda _id: 1, 1).register(1, {"x": 1})


def test_rust_loader_local_subprocess_metadata_bf16_and_requests(tmp_path: Path) -> None:
    bin_path = _find_echo_loader()
    if bin_path is None:
        pytest.skip("echo_loader example binary not built")

    data_dir = tmp_path / "corpus"
    data_dir.mkdir()
    (data_dir / "hello.txt").write_bytes(b"hello, world")

    # 1. Direct RustPreloader tests (source_metadata, list_files, info, Str/Bytes, BF16, 64 arrays).
    preloader = RustPreloader(
        None,
        2,
        loader="echo",
        backend="local",
        program=str(bin_path),
        roots=[("corpus", str(data_dir))],
        max_shared_bytes=32 << 20,
    )
    try:
        info = preloader.info
        assert info["loader"] == "echo"
        assert info["roots"] == ["corpus"]
        assert "tag" in info["params"]
        assert "blob" in info["params"]
        assert preloader.list_files("") == [("corpus", "dir", 0)]
        assert preloader.list_files("corpus") == [("hello.txt", "file", 12)]

        # Type and bounds validation for Str and Bytes parameters.
        with pytest.raises(ValueError, match="takes a str"):
            preloader.register(1, {"n": 5, "tag": b"not-str"}, ["corpus/hello.txt"])
        with pytest.raises(ValueError, match="takes bytes"):
            preloader.register(1, {"n": 5, "blob": "not-bytes"}, ["corpus/hello.txt"])
        with pytest.raises(ValueError, match="not allowed"):
            preloader.register(1, {"n": 5, "tag": "a\x00b"}, ["corpus/hello.txt"])
        with pytest.raises(ValueError, match="not allowed"):
            preloader.register(1, {"n": 5, "blob": b"x" * 513}, ["corpus/hello.txt"])

        reg = preloader.register(
            2,
            {
                "n": 5,
                "tag": "py-test",
                "blob": b"\x00\x01\xfe\xff",
                "emit_bf16": True,
                "extra_arrays": 59,
            },
            ["corpus/hello.txt"],
        )
        assert preloader.source_metadata(reg) == b"tag=py-test;n=5;blob=\x00\x01\xfe\xff"
        preloader.start()
        batch = preloader.get(reg)
        assert len(batch) == 64
        assert batch["bytes"].tobytes() == b"hello"
        assert not batch["bytes"].flags.writeable
        assert batch[RESUME_STATE].tobytes() == (1).to_bytes(8, "little")
        assert batch[METADATA].tobytes() == b"item=0;tag=py-test;note="
        assert batch["weights"].dtype == np.dtype("<u2")
        assert list(batch["weights"]) == [0x3F80, 0x4000, 0xBF80, 0x0000]
        assert list(batch["extra_58"]) == [58, 0]
    finally:
        preloader.close()

    # 2. AsyncReadyPool + RustLoader facade (metadata(key), on_request, resume).
    with AsyncReadyPool(
        [
            PoolConfig(
                "stream",
                RustLoader(
                    "echo",
                    {"n": 12, "tag": "facade", "blob": b"XYZ"},
                    ("corpus/hello.txt",),
                    on_request=True,
                ),
                ready_depth=2,
            ),
            PoolConfig(
                "resumed",
                RustLoader(
                    "echo",
                    {"n": 5, "tag": "__no_source_meta__"},
                    ("corpus/hello.txt",),
                    resume=(42).to_bytes(8, "little"),
                ),
                ready_depth=1,
            ),
        ],
        workers=2,
        backend="local",
        programs={"echo": str(bin_path)},
        roots={"corpus": str(data_dir)},
    ) as pool:
        assert pool.metadata("stream") == b"tag=facade;n=12;blob=XYZ"
        assert pool.metadata("resumed") is None

        pool.request("stream", {"take": 7, "note": "req0"})
        pool.request("stream", {"take": 3, "note": "__none__"})

        b0 = pool.get("stream")
        assert b0["bytes"].tobytes() == b"hello, "
        assert b0[METADATA].tobytes() == b"item=0;tag=facade;note=req0"
        assert b0[RESUME_STATE].tobytes() == (1).to_bytes(8, "little")

        b1 = pool.get("stream")
        assert b1["bytes"].tobytes() == b"hel"
        assert METADATA not in b1

        br = pool.get("resumed")
        assert int(br["count"][0]) == 42
        assert br[RESUME_STATE].tobytes() == (43).to_bytes(8, "little")
