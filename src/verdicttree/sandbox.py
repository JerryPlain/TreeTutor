"""Helper processes for symbolic work.

SymPy can run forever, or eat all memory, on an expression that looks harmless. Every call therefore has a deadline,
and a process that misses it is killed and replaced. The helpers also run their work in a main thread, which the
timeouts inside math-verify need.
"""

from __future__ import annotations

import asyncio
import multiprocessing
import signal
from collections.abc import Callable
from typing import Any


class SandboxError(Exception):
    """The call failed, ran out of time or took its process down."""


def _limit_memory(allowance: int) -> None:
    """Allow this much on top of what is in use now: a program that has loaded PyTorch hands its helpers a lot of it."""
    try:
        import resource

        with open("/proc/self/statm") as file:
            in_use = int(file.read().split()[0]) * resource.getpagesize()
        resource.setrlimit(resource.RLIMIT_AS, (in_use + allowance, in_use + allowance))
    except (ImportError, ValueError, OSError):  # not available on every platform; the deadline still holds
        pass


def _serve(connection, memory_bytes: int) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    import math_verify  # noqa: F401  (slow imports happen before the clock starts)
    import sympy  # noqa: F401

    _limit_memory(memory_bytes)
    connection.send("ready")
    while True:
        try:
            function, arguments = connection.recv()
        except EOFError:
            return
        try:
            reply = (True, function(*arguments))
        except BaseException as error:  # MemoryError and RecursionError included
            reply = (False, f"{type(error).__name__}: {error}")
        connection.send(reply)


class _Worker:
    def __init__(self, memory_bytes: int):
        self.memory_bytes = memory_bytes
        self.process = None

    def _start(self) -> None:
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_serve, args=(child, self.memory_bytes), daemon=True)
        self.process.start()
        child.close()
        try:
            started = self.connection.poll(120) and self.connection.recv() == "ready"
        except EOFError:
            started = False
        if not started:
            self.stop()
            raise RuntimeError("a helper process did not start")  # no fault of the call, and nothing would be checked

    def stop(self) -> None:
        if self.process is not None:
            self.process.kill()
            self.process.join()
            self.connection.close()
            self.process = None

    def run(self, function: Callable, arguments: tuple, timeout: float) -> Any:
        if self.process is None or not self.process.is_alive():
            self.stop()
            self._start()
        try:
            self.connection.send((function, arguments))
            if not self.connection.poll(timeout):
                self.stop()
                raise SandboxError(f"no result within {timeout:g} s")
            worked, value = self.connection.recv()
        except (EOFError, OSError) as error:
            self.stop()
            raise SandboxError("the helper process died") from error
        if not worked:
            raise SandboxError(value)
        return value


class Sandbox:
    """A pool of helper processes, used as ``async with Sandbox() as sandbox: await sandbox.call(function, ...)``."""

    def __init__(self, workers: int = 4, timeout: float = 10.0, memory_gb: float = 4.0):
        self.timeout = timeout
        self._workers = [_Worker(int(memory_gb * 2**30)) for _ in range(workers)]

    async def __aenter__(self) -> Sandbox:
        self._idle: asyncio.Queue[_Worker] = asyncio.Queue()
        for worker in self._workers:
            self._idle.put_nowait(worker)
        return self

    async def __aexit__(self, *_) -> None:
        for worker in self._workers:
            worker.stop()

    async def call(self, function: Callable, *arguments: Any) -> Any:
        """Run a module-level function in a helper process; raise :class:`SandboxError` if it does not succeed."""
        worker = await self._idle.get()
        try:
            return await asyncio.to_thread(worker.run, function, arguments, self.timeout)
        finally:
            self._idle.put_nowait(worker)
