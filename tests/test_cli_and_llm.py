"""Tests for CLI commands and OpenAI-compatible LLM usage/tool-call parsing."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from click.testing import CliRunner

from coding_agent.cli import main
from coding_agent.llm import LLMResponse, LLMUsage, ToolCall, _extract_usage, _parse_tool_calls


def test_extract_usage_supports_deepseek_and_openai_cache_fields() -> None:
    ds_raw = SimpleNamespace(
        prompt_tokens=1000,
        completion_tokens=120,
        total_tokens=1120,
        prompt_cache_hit_tokens=800,
        prompt_cache_miss_tokens=200,
    )
    ds_usage = _extract_usage(ds_raw, latency_ms=123.456)
    assert ds_usage.prompt_cache_hit_tokens == 800
    assert ds_usage.prompt_cache_miss_tokens == 200
    assert ds_usage.latency_ms == 123.46

    oai_raw = SimpleNamespace(
        prompt_tokens=500,
        completion_tokens=50,
        total_tokens=550,
        prompt_tokens_details=SimpleNamespace(cached_tokens=300),
    )
    oai_usage = _extract_usage(oai_raw, latency_ms=42.0)
    assert oai_usage.prompt_cache_hit_tokens == 300
    assert oai_usage.prompt_cache_miss_tokens == 200


def test_parse_tool_calls_handles_valid_non_dict_and_invalid_json() -> None:
    raw_calls = [
        SimpleNamespace(
            id="c1",
            function=SimpleNamespace(name="read_file", arguments='{"path": "a.py"}'),
        ),
        SimpleNamespace(
            id="c2",
            function=SimpleNamespace(name="read_file", arguments='["not", "a", "dict"]'),
        ),
        SimpleNamespace(
            id="c3",
            function=SimpleNamespace(name="edit_file", arguments="{bad json"),
        ),
    ]
    parsed = _parse_tool_calls(raw_calls)
    assert len(parsed) == 3
    assert parsed[0].parse_error is None
    assert parsed[0].arguments == {"path": "a.py"}
    assert parsed[1].parse_error == "Tool arguments must be a JSON object."
    assert parsed[2].parse_error is not None
    assert "Invalid JSON arguments" in parsed[2].parse_error


def test_cli_solve_exports_trace_sft_patch_and_inspect_trace(
    tmp_path: Path, monkeypatch: object
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a - b\n", "utf-8")
    (repo / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add() -> None:\n    assert add(2, 3) == 5\n", "utf-8"
    )

    responses = [
        LLMResponse(
            content="Fixing add()",
            tool_calls=[
                ToolCall(
                    id="c1",
                    name="edit_file",
                    arguments={
                        "path": "calc.py",
                        "search_block": "return a - b",
                        "replace_block": "return a + b",
                    },
                )
            ],
            usage=LLMUsage(
                prompt_tokens=200,
                completion_tokens=30,
                total_tokens=230,
                prompt_cache_hit_tokens=150,
                prompt_cache_miss_tokens=50,
                latency_ms=10.0,
            ),
        ),
        LLMResponse(
            content="Running tests",
            tool_calls=[ToolCall(id="c2", name="run_tests", arguments={})],
            usage=LLMUsage(prompt_tokens=250, completion_tokens=15, total_tokens=265),
        ),
        LLMResponse(
            content="Fixed and verified.",
            usage=LLMUsage(prompt_tokens=280, completion_tokens=10, total_tokens=290),
        ),
    ]

    class _FakeLLM:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def complete(self, **_kwargs: object) -> LLMResponse:
            return responses.pop(0)

    import coding_agent.agent as agent_mod

    monkeypatch.setattr(agent_mod, "OpenAICompatibleLLM", _FakeLLM)  # type: ignore[attr-defined]

    trace_out = tmp_path / "out" / "run.jsonl"
    sft_out = tmp_path / "out" / "sft.json"
    patch_out = tmp_path / "out" / "fix.diff"

    runner = CliRunner()
    res = runner.invoke(
        main,
        [
            "solve",
            "--repo",
            str(repo),
            "--task",
            "Fix add in calc.py",
            "--trace-out",
            str(trace_out),
            "--sft-out",
            str(sft_out),
            "--patch-out",
            str(patch_out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Status:            solved" in res.output
    assert trace_out.is_file()
    assert sft_out.is_file()
    assert patch_out.is_file()

    sft_data = json.loads(sft_out.read_text(encoding="utf-8"))
    assert sft_data["reward"] == 1.0
    assert any(m["loss_mask"] == 1 for m in sft_data["messages"])
    assert "+    return a + b" in patch_out.read_text(encoding="utf-8")

    inspect_res = runner.invoke(main, ["inspect-trace", str(trace_out)])
    assert inspect_res.exit_code == 0, inspect_res.output
    assert "Status:  solved" in inspect_res.output
