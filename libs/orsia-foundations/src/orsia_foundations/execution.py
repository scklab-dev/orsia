"""Run caller-supplied CPU tasks with native thread limits and available affinity.

Missing affinity APIs produce a warning and leave worker placement to the OS.
Pthreads OpenBLAS is limited process-wide; Apple Accelerate BLAS/LAPACK and OpenMP
parallel regions are serialized in each worker. Load native dependencies before
construction and keep native limits and affinity unchanged in tasks. See the
package README for the supported runtimes and the scope of these limits.
"""

import os
import sys
import warnings
from collections.abc import Callable, Iterable
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from ctypes import CDLL, c_int, c_uint
from ctypes.util import dllist
from threading import Lock, Thread
from typing import Any
from weakref import finalize

__all__ = ["CpuThreadPoolExecutor"]


class CpuThreadPoolExecutor(Executor):
    """Schedule futures with bounded native parallelism and available CPU pinning.

    With both affinity APIs, ``cpus=None`` selects the constructing thread's allowed
    CPUs in ascending order. Explicit CPU order is preserved. Affinity is set and
    verified before the user initializer; initialization failure breaks the pool
    as in ``ThreadPoolExecutor``.

    If either affinity API is absent, construction emits ``RuntimeWarning`` and
    workers run without pinning. With ``cpus=None``, the CPU count is
    ``os.process_cpu_count() or os.cpu_count() or 1``. Explicit CPU IDs supply only
    the count; their availability and placement cannot be verified or enforced.
    IDs must still be distinct, nonnegative and nonempty. ``max_workers=None``
    uses the selected count; an explicit positive count may not exceed it.
    With affinity, the first ``max_workers`` selected CPUs are used.

    Construction acquires a shared process-wide native-limit lease. Workers start
    lazily. Shutdown releases the lease only after workers (including their future
    callbacks) exit; nonblocking shutdown uses a joining thread. Always prefer an
    explicit context manager or shutdown over garbage-collection cleanup.

    ``map`` and context management are inherited from the public standard-library
    ``Executor`` contract, including Python 3.14 ``buffersize=None`` semantics.
    Task arguments are shared, not copied: callers own mutation, RNGs and partitioning.
    With affinity, workers use distinct CPUs within a pool. Separate pools can overlap.

    Args:
        max_workers: Worker count; None uses the selected CPU count.
        thread_name_prefix: Optional name prefix for pool worker threads.
        initializer: Optional callable run in each worker before tasks.
        initargs: Positional arguments passed to the worker initializer.
        cpus: Distinct nonnegative logical CPU IDs in preferred worker order;
            only their count is used without affinity. None uses affinity or the CPU count.
    """

    def __init__(
        self,
        max_workers: int | None = None,
        thread_name_prefix: str = "",
        initializer: Callable[..., None] | None = None,
        initargs: tuple[Any, ...] = (),
        *,
        cpus: Iterable[int] | None = None,
    ) -> None:
        """Prepare workers and acquire the process-wide native lease.

        Args:
            max_workers: Worker count; None uses the selected CPU count.
            thread_name_prefix: Optional name prefix for pool worker threads.
            initializer: Optional callable run in each worker before tasks.
            initargs: Positional arguments passed to the worker initializer.
            cpus: Distinct nonnegative logical CPU IDs in preferred worker order;
                only their count is used without affinity. None uses affinity or the CPU count.

        Warns:
            RuntimeWarning: An affinity API is absent; CPU pinning is disabled.

        Raises:
            OSError: Reading available affinity or loading a detected native library fails.
            ValueError: CPU selection or worker count is invalid.
            TypeError: The supplied initializer is not callable.
            RuntimeError: A supported native runtime or thread limit cannot be enforced.
        """
        get_affinity = getattr(os, "sched_getaffinity", None)
        set_affinity = getattr(os, "sched_setaffinity", None)
        if get_affinity is None or set_affinity is None:
            warnings.warn(
                "CPU affinity APIs are unavailable; running without CPU pinning. "
                "Explicit CPU IDs cannot be applied or verified; only their count is used.",
                RuntimeWarning,
                stacklevel=2,
            )
            allowed = None
        else:
            allowed = get_affinity(0)
        selected = _select_cpus(cpus, max_workers, allowed)
        if initializer is not None and not callable(initializer):
            raise TypeError("initializer must be a callable")
        lease = _NativeLease()
        try:
            remaining = iter(selected)
            placement_lock = Lock()

            def initialize() -> None:
                if get_affinity is not None and set_affinity is not None:
                    with placement_lock:
                        cpu = next(remaining)
                    set_affinity(0, {cpu})
                    if get_affinity(0) != {cpu}:
                        raise RuntimeError(f"Could not enforce worker affinity on CPU {cpu}")
                lease.limit_worker()
                if initializer is not None:
                    initializer(*initargs)

            pool = ThreadPoolExecutor(len(selected), thread_name_prefix, initialize)
            self._resources = _PoolResources(pool, lease)
            self._finalizer = finalize(self, _finalize_pool, self._resources)
        except BaseException:
            lease.release()
            raise

    def submit[**P, T](self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Future[T]:
        """Schedule work under the native limit and return a standard future.

        Args:
            fn: Callable to run on a pool worker.
            *args: Positional arguments passed to the callable, shared by reference.
            **kwargs: Keyword arguments passed to the callable, shared by reference.

        Returns:
            Future resolving to the callable's result or raised exception.
        """
        return self._resources.pool.submit(_run_limited, self._resources.lease, fn, args, kwargs)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        """Release pool resources after workers exit and complete their callbacks.

        Args:
            wait: Wait for workers to exit before returning when true.
            cancel_futures: Request cancellation of queued, unstarted tasks.

        Raises:
            ExceptionGroup: Synchronous shutdown could not restore native limits.
        """
        self._resources.close(wait, cancel_futures=cancel_futures)
        self._finalizer.detach()


def _run_limited[**P, T](
    lease: _NativeLease, fn: Callable[P, T], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> T:
    lease.limit_worker()
    return fn(*args, **kwargs)


def _select_cpus(
    cpus: Iterable[int] | None, max_workers: int | None, allowed: set[int] | None
) -> tuple[int, ...]:
    if cpus is None:
        selected = tuple(
            sorted(allowed)
            if allowed is not None
            else range(os.process_cpu_count() or os.cpu_count() or 1)
        )
    else:
        selected = tuple(cpus)
    if not selected or any(type(cpu) is not int or cpu < 0 for cpu in selected):
        raise ValueError("cpus must contain nonnegative integer CPU IDs")
    if len(set(selected)) != len(selected):
        raise ValueError("cpus must not contain duplicates")
    if allowed is not None and not set(selected) <= allowed:
        raise ValueError("cpus must belong to the constructing thread's allowed CPU set")
    workers = len(selected) if max_workers is None else max_workers
    if type(workers) is not int or workers <= 0 or workers > len(selected):
        raise ValueError("max_workers must be a positive integer no greater than the CPU count")
    return selected[:workers]


class _PoolResources:
    """Own the stdlib pool and its lease independently of the public wrapper."""

    def __init__(self, pool: ThreadPoolExecutor, lease: _NativeLease) -> None:
        self.pool = pool
        self.lease = lease
        self.lock = Lock()
        self.reaper: Thread | None = None

    def close(self, wait: bool, *, cancel_futures: bool = False) -> None:
        # Never hold our lock while joining workers: callbacks may call shutdown.
        self.pool.shutdown(wait=wait, cancel_futures=cancel_futures)
        if wait:
            self.lease.release()
        else:
            with self.lock:
                if self.reaper is None:
                    reaper = Thread(target=self._join, name="orsia-cpu-shutdown", daemon=False)
                    reaper.start()
                    self.reaper = reaper

    def _join(self) -> None:
        self.pool.shutdown(wait=True)
        self.lease.release()


def _finalize_pool(resources: _PoolResources) -> None:
    try:
        resources.close(False)
    except RuntimeError:
        # At interpreter exit Python has already joined stdlib pool workers and
        # forbids creating the cleanup thread. Synchronous release is safe then.
        # This also permits cleanup if thread creation fails during ordinary GC.
        resources.close(True)


_native_lock = Lock()
_native_users = 0
_native_original: list[tuple[Any, int]] = []
_native_inventory: set[str] = set()


class _OpenMPControl:
    """Bind a loaded runtime's task-local controls, without changing the caller."""

    def __init__(self, controller: Any) -> None:
        try:
            self.set_threads = controller.dynlib.omp_set_num_threads
            self.get_threads = controller.dynlib.omp_get_max_threads
            self.set_levels = controller.dynlib.omp_set_max_active_levels
            self.get_levels = controller.dynlib.omp_get_max_active_levels
        except AttributeError as error:
            raise RuntimeError(
                f"Missing OpenMP serialization controls: {controller.filepath}"
            ) from error
        for setter in (self.set_threads, self.set_levels):
            setter.argtypes = [c_int]
            setter.restype = None
        for getter in (self.get_threads, self.get_levels):
            getter.argtypes = []
            getter.restype = c_int

    def limit(self) -> None:
        self.set_threads(1)
        # Zero serializes even regions with an explicit num_threads clause;
        # disabling only nested parallelism (one active level) is insufficient.
        self.set_levels(0)
        if self.get_threads() != 1 or self.get_levels() != 0:
            raise RuntimeError("Could not enforce serial OpenMP execution in worker")


class _AccelerateControl:
    """Bind Accelerate's public per-thread BLAS/LAPACK controls (macOS 15+)."""

    def __init__(self, filepath: str) -> None:
        self.filepath = filepath
        library = CDLL(filepath)
        try:
            self.set_threading = library.BLASSetThreading
            self.get_threading = library.BLASGetThreading
        except AttributeError as error:
            raise RuntimeError(
                "Missing Apple Accelerate threading controls; macOS 15 or later is required"
            ) from error
        self.set_threading.argtypes = [c_uint]
        self.set_threading.restype = c_int
        self.get_threading.argtypes = []
        self.get_threading.restype = c_uint

    def limit(self) -> None:
        # Public BLAS_THREADING_SINGLE_THREADED enum value from thread_api.h.
        if self.set_threading(1) != 0 or self.get_threading() != 1:
            raise RuntimeError("Could not enforce single-threaded Apple Accelerate execution")


def _loaded_accelerate() -> _AccelerateControl | None:
    if sys.platform == "darwin":
        for path in dllist():
            if "/Accelerate.framework/" in path and path.endswith("/libBLAS.dylib"):
                return _AccelerateControl(path)
    return None


def _native_controllers() -> list[Any]:
    # Defer threadpoolctl's import-time OpenMP environment default until an
    # application requests an executor.
    from threadpoolctl import ThreadpoolController

    return ThreadpoolController().lib_controllers


class _NativeLease:
    """Reference-count process-wide settings; never nest restoring limit scopes."""

    def __init__(self) -> None:
        global _native_users, _native_original, _native_inventory
        self.released = False
        # Load both BLAS backends before discovery and before taking the lease lock.
        import numpy  # noqa: F401
        import scipy.linalg  # noqa: F401

        with _native_lock:
            controllers = _native_controllers()
            self.accelerate = _loaded_accelerate()
            openmp = [c for c in controllers if c.internal_api == "openmp"]
            if len(openmp) > 1:
                raise RuntimeError("Multiple OpenMP runtimes are not supported")
            self.openmp = _OpenMPControl(openmp[0]) if openmp else None
            blas = [c for c in controllers if c.internal_api != "openmp"]
            for controller in blas:
                if (
                    controller.internal_api != "openblas"
                    or controller.threading_layer != "pthreads"
                ):
                    raise RuntimeError(
                        "Unsupported native runtime: "
                        f"{controller.internal_api} ({controller.filepath}); "
                        "only pthreads OpenBLAS, Apple Accelerate and one OpenMP runtime "
                        "are supported"
                    )
            if not blas and self.accelerate is None:
                raise RuntimeError("No supported native BLAS runtime was detected")
            inventory = {c.filepath for c in controllers}
            if self.accelerate is not None:
                inventory.add(self.accelerate.filepath)
            if _native_users:
                if inventory != _native_inventory:
                    raise RuntimeError("Native libraries changed while CPU executors are alive")
                if any(c.get_num_threads() != 1 for c in blas):
                    raise RuntimeError("Native thread limits changed while CPU executors are alive")
            else:
                _native_original = _limit_native(blas)
                _native_inventory = inventory
            self.blas = blas
            _native_users += 1

    def limit_worker(self) -> None:
        # Accelerate settings and OpenMP ICVs belong to the calling thread/task.
        # Keep them for this worker's entire lifetime, including future callbacks.
        if self.accelerate is not None:
            self.accelerate.limit()
        if self.openmp is not None:
            self.openmp.limit()
        if any(c.get_num_threads() != 1 for c in self.blas):
            raise RuntimeError("Native thread limits changed while CPU executors are alive")

    def release(self) -> None:
        global _native_users, _native_original, _native_inventory
        with _native_lock:
            if self.released:
                return
            if _native_users == 1:
                _restore_native(_native_original)
                _native_original = []
                _native_inventory = set()
            _native_users -= 1
            self.released = True


def _original_thread_limits(controllers: list[Any]) -> list[tuple[Any, int]]:
    original = []
    for controller in controllers:
        threads = controller.get_num_threads()
        if threads is None or threads < 1:
            raise RuntimeError(f"Could not read native thread limit for {controller.filepath}")
        original.append((controller, threads))
    return original


def _limit_native(controllers: list[Any]) -> list[tuple[Any, int]]:
    original = _original_thread_limits(controllers)
    try:
        for controller, _ in original:
            controller.set_num_threads(1)
            if controller.get_num_threads() != 1:
                raise RuntimeError(f"Could not enforce one native thread for {controller.filepath}")
    except BaseException:
        _restore_native(original)
        raise
    return original


def _restore_native(original: list[tuple[Any, int]]) -> None:
    errors = []
    for controller, threads in reversed(original):
        try:
            controller.set_num_threads(threads)
            if controller.get_num_threads() != threads:
                raise RuntimeError(f"Could not restore native threads for {controller.filepath}")
        except Exception as error:
            errors.append(error)
    if errors:
        raise ExceptionGroup("Could not restore native thread limits", errors)
