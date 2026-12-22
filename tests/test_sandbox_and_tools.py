"""Tests for WorkspaceSandbox isolation, security, snapshots, log trimming, and ToolRegistry."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from coding_agent.sandbox import SandboxSecurityError, WorkspaceSandbox, trim_test_output
from coding_agent.tools import ToolRegistry


def _make_mini_repo(root: Path) -> None:
    (root / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a - b\n",
        encoding="utf-8",
    )
    (root / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add() -> None:\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )


def test_sandbox_isolates_edits_and_exports_diff(tmp_path: Path) -> None:
    _make_mini_repo(tmp_path)
    with WorkspaceSandbox(tmp_path) as sb:
        tools = ToolRegistry(sb)
        res = tools.execute(
            "edit_file",
            {"path": "calc.py", "search_block": "return a - b", "replace_block": "return a + b"},
        )
        assert "Successfully updated" in res
        diff = sb.get_unified_diff()
        assert "-    return a - b" in diff
        assert "+    return a + b" in diff

        test_out = json.loads(tools.execute("run_tests", {}))
        assert test_out["passed"] is True

    # Original source repository must remain untouched
    assert "return a - b" in (tmp_path / "calc.py").read_text(encoding="utf-8")


def test_sandbox_blocks_path_traversal_and_absolute_paths(tmp_path: Path) -> None:
    _make_mini_repo(tmp_path)
    with WorkspaceSandbox(tmp_path) as sb:
        with pytest.raises(SandboxSecurityError):
            sb.resolve_path("../outside.py")
        with pytest.raises(SandboxSecurityError):
            sb.resolve_path(str(tmp_path / "calc.py"))

        tools = ToolRegistry(sb)
        err = tools.execute("read_file", {"path": "../../etc/passwd"})
        assert err.startswith("SecurityError:")


def test_edit_file_syntax_gate_rejects_and_preserves_file(tmp_path: Path) -> None:
    _make_mini_repo(tmp_path)
    with WorkspaceSandbox(tmp_path) as sb:
        tools = ToolRegistry(sb)
        res = tools.execute(
            "edit_file",
            {
                "path": "calc.py",
                "search_block": "return a - b",
                "replace_block": "return a + (",
            },
        )
        assert "SyntaxError" in res
        assert "return a - b" in (sb.workspace_root / "calc.py").read_text(encoding="utf-8")


def test_snapshot_and_rollback_restores_previous_state(tmp_path: Path) -> None:
    _make_mini_repo(tmp_path)
    with WorkspaceSandbox(tmp_path) as sb:
        tools = ToolRegistry(sb)
        tools.execute(
            "edit_file",
            {"path": "calc.py", "search_block": "return a - b", "replace_block": "return a * b"},
        )
        assert "return a * b" in (sb.workspace_root / "calc.py").read_text(encoding="utf-8")

        rb = tools.execute("rollback", {"snapshot_id": "initial"})
        assert "rolled back to snapshot 'initial'" in rb
        assert "return a - b" in (sb.workspace_root / "calc.py").read_text(encoding="utf-8")


def test_syntax_error_does_not_pollute_snapshots_and_rollback_pops_stack(tmp_path: Path) -> None:
    _make_mini_repo(tmp_path)
    with WorkspaceSandbox(tmp_path) as sb:
        tools = ToolRegistry(sb)
        # Edit 1: valid
        tools.execute(
            "edit_file",
            {"path": "calc.py", "search_block": "return a - b", "replace_block": "return a + b"},
        )
        # Edit 2: syntax error (must not create a snapshot)
        err = tools.execute(
            "edit_file",
            {"path": "calc.py", "search_block": "return a + b", "replace_block": "return a + ("},
        )
        assert "SyntaxError" in err
        assert sb.snapshot_ids == ["initial", "before_edit_1"]

        # Edit 3: valid
        tools.execute(
            "edit_file",
            {"path": "calc.py", "search_block": "return a + b", "replace_block": "return a * b"},
        )
        assert sb.snapshot_ids == ["initial", "before_edit_1", "before_edit_2"]

        # Consecutive no-arg rollbacks walk backward through the snapshot stack
        rb1 = tools.execute("rollback", {})
        assert "before_edit_2" in rb1
        assert "return a + b" in (sb.workspace_root / "calc.py").read_text(encoding="utf-8")

        rb2 = tools.execute("rollback", {})
        assert "before_edit_1" in rb2
        assert "return a - b" in (sb.workspace_root / "calc.py").read_text(encoding="utf-8")


def test_sandbox_strips_sensitive_env_vars_in_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-secret-test-value")
    monkeypatch.setenv("SAFE_TEST_FLAG", "visible")
    (tmp_path / "test_env.py").write_text(
        "import os\n\n"
        "def test_no_secret_leak() -> None:\n"
        "    assert 'DEEPSEEK_API_KEY' not in os.environ\n"
        "    assert os.environ.get('SAFE_TEST_FLAG') == 'visible'\n",
        encoding="utf-8",
    )
    with WorkspaceSandbox(tmp_path) as sb:
        res = sb.run_tests()
        assert res.passed is True


def test_sandbox_enforces_subprocess_timeout(tmp_path: Path) -> None:
    (tmp_path / "test_hang.py").write_text(
        "import time\n\ndef test_slow() -> None:\n    time.sleep(5)\n",
        encoding="utf-8",
    )
    with WorkspaceSandbox(tmp_path, command_timeout_sec=1) as sb:
        result = sb.run_tests()
        assert result.passed is False
        assert result.timed_out is True
        assert "timed out" in result.output.lower()


def test_trim_test_output_preserves_failure_lines() -> None:
    filler = "\n".join(f"passed_line_{i}" for i in range(400))
    raw = (
        "header line\n"
        + filler
        + "\nFAILED tests/test_x.py::test_bug\n"
        + "E       AssertionError: expected 5 got -1\n"
        + filler
        + "\n1 failed in 0.50s"
    )
    trimmed = trim_test_output(raw, max_chars=1200)
    assert len(trimmed) <= 1200
    assert "FAILED tests/test_x.py::test_bug" in trimmed
    assert "AssertionError: expected 5 got -1" in trimmed
    assert "1 failed in 0.50s" in trimmed


def test_tool_registry_get_repo_map_and_search_code(tmp_path: Path) -> None:
    _make_mini_repo(tmp_path)
    with WorkspaceSandbox(tmp_path) as sb:
        tools = ToolRegistry(sb)
        rm = tools.execute("get_repo_map", {"focus_symbols": ["add"], "max_files": 5})
        assert "calc.py" in rm
        assert "def add(a, b)" in rm

        found = tools.execute("search_code", {"query": "return a - b", "file_glob": "*.py"})
        assert "calc.py:2:" in found

        regex_found = tools.execute(
            "search_code", {"query": r"def\s+add\(", "is_regex": True, "file_glob": "*.py"}
        )
        assert "calc.py:1:" in regex_found

        bad_regex = tools.execute("search_code", {"query": "[unclosed", "is_regex": True})
        assert bad_regex.startswith("Error: Invalid regex")
