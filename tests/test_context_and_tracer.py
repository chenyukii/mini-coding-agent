"""Tests for ContextManager compression policies and RunTrace JSONL / SFT export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from coding_agent.context import ContextManager, build_static_prefix
from coding_agent.llm import LLMResponse, LLMUsage
from coding_agent.tracer import RunTrace, StepRecord, load_jsonl_summary


class _StubSummarizer:
    def __init__(self) -> None:
        self.calls = 0

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        self.calls += 1
        return LLMResponse(
            content="Inspected calc.py; found subtraction bug.",
            usage=LLMUsage(prompt_tokens=80, completion_tokens=20, total_tokens=100),
        )


def _sample_history(turns: int = 5) -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = []
    for i in range(1, turns + 1):
        history.append(
            {
                "role": "assistant",
                "content": f"Step {i} thought",
                "tool_calls": [
                    {
                        "id": f"call_{i}",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": f'{{"path": "f{i}.py"}}'},
                    }
                ],
            }
        )
        history.append(
            {
                "role": "tool",
                "tool_call_id": f"call_{i}",
                "name": "read_file",
                "content": f"File f{i}.py line 1\n" + ("x" * 500),
            }
        )
    return history


def test_observation_masking_masks_older_outputs_and_preserves_recent() -> None:
    prefix = build_static_prefix("core.py: def foo()")
    task = {"role": "user", "content": "Fix bug"}
    history = _sample_history(turns=5)

    mgr = ContextManager(policy="observation_masking", keep_recent_observations=2)
    msgs = mgr.prepare_messages(prefix, task, history)

    # Static prefix and task message remain intact
    assert msgs[0] == prefix[0]
    assert msgs[1] == task

    tool_msgs = [m for m in msgs if m.get("role") == "tool"]
    assert len(tool_msgs) == 5
    # First 3 tool observations are masked; last 2 are kept verbatim
    for old in tool_msgs[:3]:
        assert old["content"].startswith("[observation masked: read_file")
    for recent in tool_msgs[3:]:
        assert "x" * 100 in recent["content"]


def test_llm_summary_caches_summary_and_tracks_tokens() -> None:
    prefix = build_static_prefix()
    task = {"role": "user", "content": "Fix bug"}
    history = _sample_history(turns=4)
    stub = _StubSummarizer()

    mgr = ContextManager(policy="llm_summary", keep_recent_observations=2, summarizer_llm=stub)
    msgs1 = mgr.prepare_messages(prefix, task, history)
    msgs2 = mgr.prepare_messages(prefix, task, history)

    assert stub.calls == 1  # cached when split index hasn't advanced
    assert mgr.summary_tokens_used == 100
    assert any("Working Memory Summary" in str(m.get("content", "")) for m in msgs1)
    assert msgs1 == msgs2


def test_trace_jsonl_roundtrip_and_sft_loss_mask(tmp_path: Path) -> None:
    trace = RunTrace(
        task="Fix add()",
        repo_path="/tmp/repo",
        context_policy="observation_masking",
        use_repo_map=True,
        model="deepseek-chat",
        status="solved",
        tests_passed=True,
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "calling tool"},
            {"role": "tool", "tool_call_id": "c1", "name": "run_tests", "content": "ok"},
            {"role": "assistant", "content": "done"},
        ],
    )
    trace.add_step(
        StepRecord(
            step=1,
            assistant_content="calling tool",
            usage=LLMUsage(
                prompt_tokens=1000,
                completion_tokens=100,
                total_tokens=1100,
                prompt_cache_hit_tokens=800,
                prompt_cache_miss_tokens=200,
                latency_ms=420.0,
            ),
        )
    )

    out_path = tmp_path / "run.jsonl"
    trace.save_jsonl(out_path)
    loaded = load_jsonl_summary(out_path)
    assert loaded["summary"]["status"] == "solved"
    assert loaded["summary"]["prefix_cache_hit_rate"] == 0.8

    sft = trace.export_sft_trajectory()
    assert sft["reward"] == 1.0
    assert [m["loss_mask"] for m in sft["messages"]] == [0, 0, 1, 0, 1]

    sft_path = tmp_path / "sft.json"
    trace.save_sft_trajectory(sft_path)
    assert sft_path.is_file()
    assert '"loss_mask": 1' in sft_path.read_text(encoding="utf-8")


def test_episodic_compaction_stays_append_only_until_threshold_then_compacts_once() -> None:
    prefix = build_static_prefix("core.py: def foo()")
    task = {"role": "user", "content": "Fix bug"}
    history = _sample_history(turns=5)
    stub = _StubSummarizer()

    mgr = ContextManager(
        policy="episodic_compaction",
        keep_recent_observations=2,
        summarizer_llm=stub,
        compaction_token_threshold=5000,
    )

    # Below threshold: 100% append-only (identical to full), zero summarizer calls
    msgs_below = mgr.prepare_messages(prefix, task, history[:6], last_prompt_tokens=1500)
    assert stub.calls == 0
    assert mgr.compaction_count == 0
    assert msgs_below == [*prefix, task, *history[:6]]

    # Crossing threshold triggers exactly one episodic compaction checkpoint
    msgs_compacted = mgr.prepare_messages(prefix, task, history, last_prompt_tokens=6000)
    assert stub.calls == 1
    assert mgr.compaction_count == 1
    assert mgr.summary_tokens_used == 100
    assert any(
        "Episodic Working Memory Checkpoint" in str(m.get("content", "")) for m in msgs_compacted
    )

    # Next turn appends cleanly without re-triggering compaction on stale pre-compaction tokens
    extra_turn = _sample_history(turns=1)
    msgs_after = mgr.prepare_messages(
        prefix, task, [*history, *extra_turn], last_prompt_tokens=6000
    )
    assert stub.calls == 1
    assert mgr.compaction_count == 1
    assert msgs_after[: len(msgs_compacted)] == msgs_compacted
