"""Check one step: SymPy tests its calculations, then the judge model reads the report and decides."""

from __future__ import annotations

from dataclasses import dataclass

from . import prompts
from .answers import last_boxed, same_answer
from .claims import test_claims
from .llm import Chat, Incomplete
from .sandbox import Sandbox, SandboxError
from .tree import Node, Problem


@dataclass
class Verifier:
    policy: Chat
    judge: Chat
    sandbox: Sandbox
    judge_tokens: int = 4096
    attempts: int = 3

    async def check(self, problem: Problem, earlier: list[str], node: Node) -> None:
        """Fill in the node's verdict, the tool's report and the reason."""
        node.tool, node.report = await self._test(problem, earlier, node.step)
        messages = prompts.judge(problem.text, earlier, node.step, node.report)
        for attempt in range(self.attempts):
            try:
                answer = (
                    await self.judge.chat(messages, temperature=0.6 if attempt else 0.0, max_tokens=self.judge_tokens)
                )[0]
            except Incomplete:
                continue
            judgement = prompts.read_judgement(answer)
            if judgement:
                node.verdict, node.reason = judgement
                return
        # Still no verdict: it stays 0, counts for nothing in the search and never becomes a training label.

    async def _test(self, problem: Problem, earlier: list[str], step: str) -> tuple[str, list[str]]:
        try:
            answer = (await self.policy.chat(prompts.claims(problem.text, earlier, step), max_tokens=400))[0]
        except Incomplete:
            return "unknown", []
        claims = prompts.read_claims(answer)
        if not claims:
            return "unknown", []
        try:
            status, report = await self.sandbox.call(test_claims, claims)
        except SandboxError as error:
            return "unknown", [f"the claims could not be tested: {error}"]
        return status, report

    async def grade(self, problem: Problem, node: Node) -> None:
        """If the step states a final answer, compare it with the known one."""
        node.answer = last_boxed(node.work)
        if node.answer is None:
            return
        try:
            right = await self.sandbox.call(same_answer, problem.answer, node.answer)
        except SandboxError:
            right = False
        node.outcome = 1 if right else -1
