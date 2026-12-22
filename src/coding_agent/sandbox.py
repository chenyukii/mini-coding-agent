"""Isolated workspace sandbox with path containment, snapshots, diffing, and test execution."""

from __future__ import annotations

import difflib
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

_SKIP_COPY_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
}

_SENSITIVE_ENV_MARKERS = ("API_KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL", "AUTH")

_FAILED_TEST_RE = re.compile(r"^FAILED\s+([^\s]+)", re.MULTILINE)


class SandboxSecurityError(ValueError):
    """Raised when a requested path escapes the isolated workspace root."""


@dataclass
class TestRunResult:
    """Structured result from running tests inside the sandbox."""

    passed: bool
    exit_code: int
    timed_out: bool = False
    failed_tests: list[str] = field(default_factory=list)
    output: str = ""
    raw_output_chars: int = 0


def trim_test_output(raw_output: str, max_chars: int = 6000) -> str:
    """Trim large test logs while preserving head, tail, and key failure/traceback blocks."""
    if len(raw_output) <= max_chars:
        return raw_output

    lines = raw_output.splitlines()
    key_indices: set[int] = set()
    for idx, line in enumerate(lines):
        if any(
            marker in line
            for marker in (
                "FAILED ",
                "ERROR ",
                "Traceback (most recent call last):",
                "AssertionError",
                "TypeError:",
                "ValueError:",
                "KeyError:",
                "AttributeError:",
                "SyntaxError:",
                "E       ",
            )
        ):
            for near in range(max(0, idx - 1), min(len(lines), idx + 3)):
                key_indices.add(near)

    head_budget = max_chars // 4
    tail_budget = max_chars // 3
    head = raw_output[:head_budget]
    tail = raw_output[-tail_budget:]

    extracted = "\n".join(lines[i] for i in sorted(key_indices))
    middle_budget = max(max_chars - head_budget - tail_budget - 160, 200)
    if len(extracted) > middle_budget:
        extracted = extracted[:middle_budget] + "\n... [key failure lines truncated]"

    omitted = len(raw_output) - len(head) - len(tail)
    parts = [
        head.rstrip(),
        f"\n... [trimmed {omitted:,} chars; key failure lines extracted below] ...",
    ]
    if extracted.strip():
        parts.append(extracted)
    parts.append("... [tail] ...\n" + tail.lstrip())
    combined = "\n".join(parts)
    if len(combined) > max_chars:
        return combined[: max_chars - 30] + "\n... [truncated to max_chars]"
    return combined


def _ignore_copy(_directory: str, names: list[str]) -> set[str]:
    return {name for name in names if name in _SKIP_COPY_DIRS}


class WorkspaceSandbox:
    """Isolated temporary copy of a repository with snapshot/rollback and test execution."""

    def __init__(
        self,
        source_repo: Path,
        test_command: str = "pytest -q",
        command_timeout_sec: int = 30,
        max_output_chars: int = 6000,
    ) -> None:
        self.source_repo = source_repo.resolve()
        if not self.source_repo.is_dir():
            raise FileNotFoundError(f"Repository directory not found: {self.source_repo}")

        self.test_command = test_command
        self.command_timeout_sec = command_timeout_sec
        self.max_output_chars = max_output_chars

        self._temp_dir = Path(tempfile.mkdtemp(prefix="coding_agent_ws_"))
        self.workspace_root = (self._temp_dir / "repo").resolve()
        shutil.copytree(self.source_repo, self.workspace_root, ignore=_ignore_copy)

        self._snapshots: dict[str, dict[str, bytes]] = {}
        self._snapshot_order: list[str] = []
        self._baseline: dict[str, bytes] = self._capture_tree()
        self.create_snapshot("initial")

    def close(self) -> None:
        """Delete the temporary isolated workspace directory."""
        if self._temp_dir.exists():
            shutil.rmtree(self._temp_dir, ignore_errors=True)

    def __enter__(self) -> WorkspaceSandbox:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def resolve_path(self, rel_path: str) -> Path:
        """Resolve a relative path strictly inside workspace_root (blocks traversal/escapes)."""
        if not rel_path or rel_path.strip() == "":
            raise SandboxSecurityError("Path must not be empty.")
        candidate = Path(rel_path)
        if candidate.is_absolute():
            raise SandboxSecurityError(f"Absolute paths are not allowed: {rel_path}")
        resolved = (self.workspace_root / candidate).resolve()
        try:
            resolved.relative_to(self.workspace_root)
        except ValueError as exc:
            raise SandboxSecurityError(f"Path escapes workspace root: {rel_path!r}") from exc
        return resolved

    def _capture_tree(self) -> dict[str, bytes]:
        state: dict[str, bytes] = {}
        for path in sorted(self.workspace_root.rglob("*")):
            if path.is_dir():
                continue
            rel_parts = path.relative_to(self.workspace_root).parts
            if any(part in _SKIP_COPY_DIRS for part in rel_parts):
                continue
            rel = path.relative_to(self.workspace_root).as_posix()
            try:
                state[rel] = path.read_bytes()
            except OSError:
                continue
        return state

    def create_snapshot(self, label: str | None = None) -> str:
        """Save an in-memory snapshot of all workspace files for later rollback."""
        snap_id = label or f"snap_{len(self._snapshot_order)}"
        self._snapshots[snap_id] = self._capture_tree()
        if snap_id not in self._snapshot_order:
            self._snapshot_order.append(snap_id)
        return snap_id

    @property
    def snapshot_ids(self) -> list[str]:
        return list(self._snapshot_order)

    def rollback(self, snapshot_id: str | None = None) -> str:
        """Restore workspace files to a named snapshot (or pop the most recent prior snapshot)."""
        pop_latest = False
        if snapshot_id is None:
            target_id = self._snapshot_order[-1]
            pop_latest = len(self._snapshot_order) > 1
        else:
            if snapshot_id not in self._snapshots:
                available = ", ".join(self._snapshot_order)
                raise KeyError(f"Unknown snapshot {snapshot_id!r}. Available: {available}")
            target_id = snapshot_id

        target_files = self._snapshots[target_id]
        current_files = self._capture_tree()

        # Remove files added since the snapshot
        for rel in set(current_files) - set(target_files):
            target_path = self.workspace_root / rel
            if target_path.exists():
                target_path.unlink()

        # Restore modified or deleted files
        for rel, data in target_files.items():
            if current_files.get(rel) != data:
                target_path = self.workspace_root / rel
                target_path.parent.mkdir(parents=True, exist_ok=True)
                target_path.write_bytes(data)

        if pop_latest:
            self._snapshot_order.pop()

        return target_id

    def get_unified_diff(self) -> str:
        """Generate a unified diff between the initial workspace and current state."""
        current = self._capture_tree()
        all_paths = sorted(set(self._baseline) | set(current))
        chunks: list[str] = []
        for rel in all_paths:
            old_bytes = self._baseline.get(rel)
            new_bytes = current.get(rel)
            if old_bytes == new_bytes:
                continue
            old_text = (
                (old_bytes or b"").decode("utf-8", errors="replace").splitlines(keepends=True)
            )
            new_text = (
                (new_bytes or b"").decode("utf-8", errors="replace").splitlines(keepends=True)
            )
            diff_lines = list(
                difflib.unified_diff(
                    old_text,
                    new_text,
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                )
            )
            if diff_lines:
                chunks.append("".join(diff_lines))
        return "\n".join(chunks)

    def _build_test_argv(self, test_path: str | None = None) -> list[str]:
        tokens = shlex.split(self.test_command, posix=os.name != "nt")
        if not tokens:
            tokens = ["pytest", "-q"]
        # Ensure pytest/python runs with the active interpreter so venv packages are visible.
        first = tokens[0].lower()
        if first in ("pytest", "pytest.exe"):
            argv = [sys.executable, "-m", "pytest", *tokens[1:]]
        elif first in ("python", "python3", "python.exe"):
            argv = [sys.executable, *tokens[1:]]
        else:
            argv = tokens

        if test_path:
            resolved = self.resolve_path(test_path)
            argv.append(str(resolved.relative_to(self.workspace_root).as_posix()))
        return argv

    def run_tests(self, test_path: str | None = None) -> TestRunResult:
        """Run tests inside the isolated workspace with timeout and smart output trimming."""
        argv = self._build_test_argv(test_path=test_path)
        env = {
            k: v
            for k, v in os.environ.items()
            if not any(marker in k.upper() for marker in _SENSITIVE_ENV_MARKERS)
        }
        # Add workspace root and optional src/ to PYTHONPATH so local packages import cleanly.
        py_paths = [str(self.workspace_root)]
        src_dir = self.workspace_root / "src"
        if src_dir.is_dir():
            py_paths.insert(0, str(src_dir))
        existing_pp = env.get("PYTHONPATH")
        if existing_pp:
            py_paths.append(existing_pp)
        env["PYTHONPATH"] = os.pathsep.join(py_paths)

        try:
            proc = subprocess.run(
                argv,
                cwd=self.workspace_root,
                env=env,
                capture_output=True,
                text=True,
                timeout=self.command_timeout_sec,
            )
            raw = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
            raw = raw.strip()
            failed = _FAILED_TEST_RE.findall(raw)
            return TestRunResult(
                passed=proc.returncode == 0,
                exit_code=proc.returncode,
                timed_out=False,
                failed_tests=failed,
                output=trim_test_output(raw, max_chars=self.max_output_chars),
                raw_output_chars=len(raw),
            )
        except subprocess.TimeoutExpired as exc:
            out_part = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            err_part = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or "")
            )
            partial = (out_part + "\n" + err_part).strip()
            msg = f"Test command timed out after {self.command_timeout_sec}s."
            if partial:
                msg += "\n" + trim_test_output(partial, max_chars=self.max_output_chars - 100)
            return TestRunResult(
                passed=False,
                exit_code=-1,
                timed_out=True,
                failed_tests=[],
                output=msg,
                raw_output_chars=len(partial),
            )
