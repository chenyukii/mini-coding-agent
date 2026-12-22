"""Fine-grained coding tools with Pydantic schemas, AST syntax gate, and safe rollback."""

from __future__ import annotations

import ast
import fnmatch
import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from coding_agent.repo_map import RepoMapBuilder
from coding_agent.sandbox import SandboxSecurityError, TestRunResult, WorkspaceSandbox

_SKIP_SEARCH_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
}


class GetRepoMapArgs(BaseModel):
    focus_symbols: list[str] | None = Field(
        default=None,
        description="Optional symbol or file names to boost in PageRank ranking.",
    )
    max_files: int = Field(default=20, ge=1, le=50)


class ReadFileArgs(BaseModel):
    path: str = Field(..., description="Relative file path inside the repository.")
    start_line: int = Field(default=1, ge=1, description="1-indexed start line.")
    end_line: int = Field(default=120, ge=1, description="1-indexed inclusive end line.")


class SearchCodeArgs(BaseModel):
    query: str = Field(..., min_length=1, description="Literal substring or regex pattern.")
    is_regex: bool = Field(default=False, description="Interpret query as a regular expression.")
    file_glob: str = Field(default="*.py", description="Filename glob filter (e.g. '*.py').")
    max_matches: int = Field(default=30, ge=1, le=100)


class EditFileArgs(BaseModel):
    path: str = Field(..., description="Relative path to the file to edit.")
    search_block: str = Field(
        ...,
        min_length=1,
        description="Exact existing code snippet to locate (must match uniquely).",
    )
    replace_block: str = Field(
        ...,
        description="Replacement code snippet (may be empty to delete search_block).",
    )


class RunTestsArgs(BaseModel):
    test_path: str | None = Field(
        default=None,
        description="Optional relative path to a specific test file; omit to run full suite.",
    )


class RollbackArgs(BaseModel):
    snapshot_id: str | None = Field(
        default=None,
        description="Snapshot ID to restore (e.g. 'initial' or 'before_edit_1'); omit for latest.",
    )


def _schema_for(name: str, description: str, model: type[BaseModel]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": model.model_json_schema(),
        },
    }


class ToolRegistry:
    """Executes fine-grained coding tools against an isolated WorkspaceSandbox."""

    def __init__(self, sandbox: WorkspaceSandbox, repo_map_max_chars: int = 6000) -> None:
        self.sandbox = sandbox
        self.repo_map_max_chars = repo_map_max_chars
        self.edit_count = 0
        self.last_test_result: TestRunResult | None = None
        self._schemas: dict[str, tuple[type[BaseModel], str]] = {
            "get_repo_map": (
                GetRepoMapArgs,
                "Return an AST PageRank map of Python files and their class/function signatures.",
            ),
            "read_file": (
                ReadFileArgs,
                "Read a line range from a file inside the repository with 1-indexed line numbers.",
            ),
            "search_code": (
                SearchCodeArgs,
                "Search for a substring or regex across repository files.",
            ),
            "edit_file": (
                EditFileArgs,
                (
                    "Replace an exact unique code block in a file. Automatically validates "
                    "Python syntax and reverts on SyntaxError."
                ),
            ),
            "run_tests": (
                RunTestsArgs,
                "Run the test suite (or a single test file) inside the isolated sandbox.",
            ),
            "rollback": (
                RollbackArgs,
                "Restore the workspace to a saved snapshot (e.g. 'initial' or before an edit).",
            ),
        }

    def openai_tools(self) -> list[dict[str, Any]]:
        """Return OpenAI-compatible function-calling tool definitions."""
        return [_schema_for(name, desc, model) for name, (model, desc) in self._schemas.items()]

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Validate arguments with Pydantic and execute the named tool safely."""
        if name not in self._schemas:
            valid = ", ".join(sorted(self._schemas))
            return f"Error: Unknown tool {name!r}. Available tools: {valid}."

        schema_cls, _ = self._schemas[name]
        try:
            parsed = schema_cls.model_validate(arguments)
        except ValidationError as exc:
            return f"Error: Invalid arguments for {name}: {exc}"

        try:
            if name == "get_repo_map":
                assert isinstance(parsed, GetRepoMapArgs)
                return self._get_repo_map(parsed)
            if name == "read_file":
                assert isinstance(parsed, ReadFileArgs)
                return self._read_file(parsed)
            if name == "search_code":
                assert isinstance(parsed, SearchCodeArgs)
                return self._search_code(parsed)
            if name == "edit_file":
                assert isinstance(parsed, EditFileArgs)
                return self._edit_file(parsed)
            if name == "run_tests":
                assert isinstance(parsed, RunTestsArgs)
                return self._run_tests(parsed)
            if name == "rollback":
                assert isinstance(parsed, RollbackArgs)
                return self._rollback(parsed)
        except SandboxSecurityError as exc:
            return f"SecurityError: {exc}"
        except Exception as exc:  # noqa: BLE001
            return f"Error executing {name}: {type(exc).__name__}: {exc}"
        return f"Error: Unhandled tool {name!r}."

    def _get_repo_map(self, args: GetRepoMapArgs) -> str:
        builder = RepoMapBuilder(self.sandbox.workspace_root)
        return builder.render(
            focus_symbols=args.focus_symbols,
            max_files=args.max_files,
            max_chars=self.repo_map_max_chars,
        )

    def _read_file(self, args: ReadFileArgs) -> str:
        path = self.sandbox.resolve_path(args.path)
        if not path.is_file():
            hint = self._suggest_similar_paths(args.path)
            return f"Error: File not found: {args.path}.{hint}"
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        start = min(args.start_line, max(total, 1))
        end = min(max(args.end_line, start), total)
        numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
        header = f"File: {args.path} (showing lines {start}-{end} of {total})"
        return header + "\n" + "\n".join(numbered)

    def _search_code(self, args: SearchCodeArgs) -> str:
        matches: list[str] = []
        pattern: re.Pattern[str] | None = None
        if args.is_regex:
            try:
                pattern = re.compile(args.query)
            except re.error as exc:
                return f"Error: Invalid regex {args.query!r}: {exc}"

        root = self.sandbox.workspace_root
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel_parts = path.relative_to(root).parts
            if any(part in _SKIP_SEARCH_DIRS for part in rel_parts):
                continue
            if not fnmatch.fnmatch(path.name, args.file_glob):
                continue
            rel = path.relative_to(root).as_posix()
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for idx, line in enumerate(text.splitlines(), start=1):
                matched = bool(pattern.search(line)) if pattern else (args.query in line)
                if matched:
                    matches.append(f"{rel}:{idx}: {line.strip()[:140]}")
                    if len(matches) >= args.max_matches:
                        return "\n".join(matches) + f"\n... (capped at {args.max_matches} matches)"
        if not matches:
            return f"No matches found for {args.query!r} in {args.file_glob}."
        return "\n".join(matches)

    def _edit_file(self, args: EditFileArgs) -> str:
        path = self.sandbox.resolve_path(args.path)
        if not path.is_file():
            hint = self._suggest_similar_paths(args.path)
            return f"Error: File not found: {args.path}.{hint}"

        original = path.read_text(encoding="utf-8")
        occurrences = original.count(args.search_block)
        if occurrences == 0:
            return (
                f"Error: search_block not found in {args.path}. "
                "Read the exact lines with read_file and ensure whitespace matches."
            )
        if occurrences > 1:
            return (
                f"Error: search_block matched {occurrences} times in {args.path}. "
                "Include more surrounding context lines so the match is unique."
            )

        updated = original.replace(args.search_block, args.replace_block, 1)

        # Syntax gate for Python files: reject before saving a snapshot or writing.
        if path.suffix == ".py":
            try:
                ast.parse(updated, filename=args.path)
            except SyntaxError as exc:
                return (
                    f"Error: Edit rejected due to Python SyntaxError at line {exc.lineno}: "
                    f"{exc.msg}. File {args.path} was left unchanged."
                )

        snap_id = self.sandbox.create_snapshot(f"before_edit_{self.edit_count + 1}")
        path.write_text(updated, encoding="utf-8")
        self.edit_count += 1
        return (
            f"Successfully updated {args.path} (snapshot '{snap_id}' saved before edit; "
            f"syntax check passed)."
        )

    def _run_tests(self, args: RunTestsArgs) -> str:
        result = self.sandbox.run_tests(test_path=args.test_path)
        self.last_test_result = result
        payload = {
            "passed": result.passed,
            "exit_code": result.exit_code,
            "timed_out": result.timed_out,
            "failed_tests": result.failed_tests,
            "output": result.output,
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def _rollback(self, args: RollbackArgs) -> str:
        try:
            restored = self.sandbox.rollback(args.snapshot_id)
        except KeyError as exc:
            return f"Error: {exc}"
        return (
            f"Workspace rolled back to snapshot '{restored}'. "
            f"Available snapshots: {self.sandbox.snapshot_ids}"
        )

    def _suggest_similar_paths(self, requested: str) -> str:
        target_name = Path(requested).name.lower()
        root = self.sandbox.workspace_root
        candidates: list[str] = []
        for path in sorted(root.rglob("*.py")):
            rel_parts = path.relative_to(root).parts
            if any(part in _SKIP_SEARCH_DIRS for part in rel_parts):
                continue
            if path.name.lower() == target_name or target_name in path.name.lower():
                candidates.append(path.relative_to(root).as_posix())
                if len(candidates) >= 5:
                    break
        if candidates:
            return f" Did you mean: {', '.join(candidates)}?"
        return ""
