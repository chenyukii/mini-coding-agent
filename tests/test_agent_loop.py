"""End-to-end tests for CodingAgent loop with real sandbox execution and scripted LLM."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from coding_agent.agent import CodingAgent
from coding_agent.config import AgentConfig
from coding_agent.llm import LLMResponse, LLMUsage, ToolCall


class ScriptedLLM:
    """Deterministic LLM stub returning pre-scripted responses while recording sent prompts."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.received_messages: list[list[dict[str, Any]]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        self.received_messages.append(messages)
        if not self._responses:
            return LLMResponse(
                content="Done.",
                usage=LLMUsage(prompt_tokens=50, completion_tokens=5, total_tokens=55),
            )
        return self._responses.pop(0)


def _usage() -> LLMUsage:
    return LLMUsage(
        prompt_tokens=200,
        completion_tokens=40,
        total_tokens=240,
        prompt_cache_hit_tokens=120,
        prompt_cache_miss_tokens=80,
        latency_ms=10.0,
    )


def _make_buggy_repo(root: Path) -> None:
    (root / "pricing.py").write_text(
        "def discounted_price(price: float, discount_pct: float) -> float:\n"
        "    # Bug: adds discount instead of subtracting\n"
        "    return round(price * (1 + discount_pct / 100.0), 2)\n",
        encoding="utf-8",
    )
    (root / "test_pricing.py").write_text(
        "from pricing import discounted_price\n\n"
        "def test_discount() -> None:\n"
        "    assert discounted_price(100.0, 20.0) == 80.0\n",
        encoding="utf-8",
    )


def test_agent_solves_bug_via_tdd_loop_and_recovers_from_syntax_error(tmp_path: Path) -> None:
    _make_buggy_repo(tmp_path)
    llm = ScriptedLLM(
        [
            # Step 1: read file
            LLMResponse(
                content="Inspecting pricing.py",
                tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "pricing.py"})],
                usage=_usage(),
            ),
            # Step 2: introduce a syntax error (rejected by AST gate)
            LLMResponse(
                content="Applying edit",
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="edit_file",
                        arguments={
                            "path": "pricing.py",
                            "search_block": "return round(price * (1 + discount_pct / 100.0), 2)",
                            "replace_block": "return round(price * (1 - discount_pct / 100.0, 2)",
                        },
                    )
                ],
                usage=_usage(),
            ),
            # Step 3: apply valid fix
            LLMResponse(
                content="Fixing syntax error and applying valid patch",
                tool_calls=[
                    ToolCall(
                        id="c3",
                        name="edit_file",
                        arguments={
                            "path": "pricing.py",
                            "search_block": "return round(price * (1 + discount_pct / 100.0), 2)",
                            "replace_block": "return round(price * (1 - discount_pct / 100.0), 2)",
                        },
                    )
                ],
                usage=_usage(),
            ),
            # Step 4: try to finish without running tests -> triggers verification nudge
            LLMResponse(content="All fixed!", usage=_usage()),
            # Step 5: run_tests after nudge
            LLMResponse(
                content="Running tests to verify",
                tool_calls=[ToolCall(id="c4", name="run_tests", arguments={})],
                usage=_usage(),
            ),
            # Step 6: finish
            LLMResponse(content="Verified: all tests pass.", usage=_usage()),
        ]
    )

    cfg = AgentConfig(model="stub", api_key="test", max_steps=10, use_repo_map=True)
    trace_file = tmp_path / "trace.jsonl"
    trace = CodingAgent(cfg, llm=llm).solve(
        repo_path=tmp_path,
        task="Fix discounted_price in pricing.py",
        trace_path=trace_file,
    )

    assert trace.status == "solved"
    assert trace.tests_passed is True
    assert "-    return round(price * (1 + discount_pct / 100.0), 2)" in trace.patch_diff
    assert "+    return round(price * (1 - discount_pct / 100.0), 2)" in trace.patch_diff
    assert any(step.note == "verification_nudge" for step in trace.steps)
    assert trace_file.is_file()
    # Repo Map should be present in the static system prefix
    assert "discounted_price" in llm.received_messages[0][0]["content"]


def test_agent_loop_guard_stops_repeated_calls(tmp_path: Path) -> None:
    _make_buggy_repo(tmp_path)
    repeated = [
        LLMResponse(
            content="Reading again",
            tool_calls=[ToolCall(id=f"c{i}", name="read_file", arguments={"path": "pricing.py"})],
            usage=_usage(),
        )
        for i in range(6)
    ]
    cfg = AgentConfig(model="stub", api_key="test", max_steps=10, max_repeated_calls=2)
    trace = CodingAgent(cfg, llm=ScriptedLLM(repeated)).solve(
        repo_path=tmp_path,
        task="Fix pricing.py",
    )

    assert trace.status == "loop_stopped"
    assert trace.tests_passed is False
    assert any(s.note == "loop_nudge" for s in trace.steps)
    assert any(s.note == "loop_stopped" for s in trace.steps)
