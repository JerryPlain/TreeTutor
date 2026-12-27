import sys

import pytest

from verdicttree.answers import last_boxed, same_answer
from verdicttree.sandbox import Sandbox, SandboxError


def test_last_boxed_counts_braces():
    assert last_boxed(r"so \boxed{\frac{1}{\sqrt{2^{n}}}}.") == r"\frac{1}{\sqrt{2^{n}}}"
    assert last_boxed(r"\boxed{1} then \boxed{2}") == "2"
    assert last_boxed(r"\boxed{\{1, 2\}}") == r"\{1, 2\}"
    assert last_boxed(r"the answer is $\boxed 7$.") == "7"
    assert last_boxed(r"\boxed{1} and a cut-off \boxed{2") == "1"
    assert last_boxed("no answer") is None


@pytest.mark.parametrize(
    "gold, answer, same",
    [
        (r"\frac{1}{2}", "0.5", True),
        (r"\dfrac12", r"\frac{1}{2}", True),
        (r"\left( 3, \frac{\pi}{2} \right)", r"(3,\pi/2)", True),
        (r"\text{even}", r"\text{even}", True),
        ("5", "x=5", True),
        ("12", "13", False),
        ("(1,2)", "(2,1)", False),
    ],
)
def test_same_answer(gold, answer, same):
    assert same_answer(gold, answer) is same


def _spin():
    while True:
        pass


def _double(number):
    return 2 * number


def _hoard(gigabytes):
    return len(bytearray(gigabytes * 2**30))


@pytest.mark.skipif(sys.platform != "linux", reason="the memory limit needs Linux")
async def test_sandbox_stops_what_takes_too_much_memory():
    async with Sandbox(workers=1, memory_gb=1) as sandbox:
        with pytest.raises(SandboxError, match="MemoryError"):
            await sandbox.call(_hoard, 2)
        assert await sandbox.call(_double, 21) == 42


async def test_sandbox_kills_what_takes_too_long_and_recovers():
    async with Sandbox(workers=1, timeout=1) as sandbox:
        with pytest.raises(SandboxError, match="no result"):
            await sandbox.call(_spin)
        assert await sandbox.call(_double, 21) == 42
        with pytest.raises(SandboxError, match="TypeError"):
            await sandbox.call(_double)
