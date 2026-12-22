"""Official BigCodeBench-Hard (v0.1.2, Instruct, stdlib-only) ablation benchmark.

Compares same-backbone (DeepSeek-Chat, temperature=0.0):
  1. Zero-Shot: single LLM completion graded on held-out official unit tests.
  2. CodingAgent (Sandbox TDD Self-Repair): runs CodingAgent from src/coding_agent
     in an isolated workspace (NO held-out tests exposed); the agent implements
     solution.py, writes its own tests in test_agent.py, runs sandboxed pytest
     to self-repair, and is graded on the official held-out unittest suite.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from coding_agent.agent import CodingAgent
from coding_agent.config import AgentConfig
from coding_agent.llm import OpenAICompatibleLLM

CACHE_PATH = Path(__file__).parent / "cache" / "bigcodebench_hard_stdlib.json"
RESULTS_PATH = Path(__file__).parent / "results" / "bigcodebench_hard_results.json"

_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_USER_PATH_RE = re.compile(r"[A-Za-z]:\\+Users\\+[^\\/\s\"']+|/Users/[^/\s\"']+|/home/[^/\s\"']+")


def _sanitize_error_tail(text: str) -> str:
    """Redact local machine user paths before persisting evaluation results."""
    return _USER_PATH_RE.sub("<USER_HOME>", text)


def fetch_stdlib_tasks() -> list[dict[str, Any]]:
    """Fetch and cache the 34 stdlib-only tasks from official bigcode/bigcodebench-hard v0.1.2."""
    if CACHE_PATH.is_file():
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    stdlib_names = set(sys.stdlib_module_names)
    rows: list[dict[str, Any]] = []
    for offset in (0, 100):
        resp = httpx.get(
            "https://datasets-server.huggingface.co/rows",
            params={
                "dataset": "bigcode/bigcodebench-hard",
                "config": "default",
                "split": "v0.1.2",
                "offset": offset,
                "length": 100,
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        for item in resp.json().get("rows", []):
            row = item["row"]
            libs = ast.literal_eval(row["libs"]) if isinstance(row["libs"], str) else row["libs"]
            if all(lib in stdlib_names for lib in libs):
                rows.append(
                    {
                        "task_id": row["task_id"],
                        "entry_point": row["entry_point"],
                        "instruct_prompt": row["instruct_prompt"],
                        "code_prompt": row["code_prompt"],
                        "canonical_solution": row["canonical_solution"],
                        "test": row["test"],
                        "libs": libs,
                    }
                )

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def grade_solution(solution_code: str, test_code: str, timeout_sec: int = 20) -> tuple[bool, str]:
    """Execute solution + official held-out unittest suite in an isolated temp directory."""
    with tempfile.TemporaryDirectory(prefix="bcb_grade_") as td:
        td_path = Path(td)
        runner = (
            f"{solution_code}\n\n"
            f"{test_code}\n\n"
            "if __name__ == '__main__':\n"
            "    unittest.main(verbosity=1)\n"
        )
        script_path = td_path / "run_eval.py"
        script_path.write_text(runner, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=td_path,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            output = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            return proc.returncode == 0, output[-600:]
        except subprocess.TimeoutExpired:
            return False, f"Timeout after {timeout_sec}s"


def filter_runnable_tasks(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only tasks whose official canonical_solution passes in this OS/Python environment."""
    runnable: list[dict[str, Any]] = []
    for task in tasks:
        full_canonical = f"{task['code_prompt']}\n{task['canonical_solution']}"
        ok, _ = grade_solution(full_canonical, task["test"], timeout_sec=15)
        if ok:
            runnable.append(task)
    return runnable


def extract_python_code(text: str) -> str:
    blocks = _CODE_BLOCK_RE.findall(text)
    if blocks:
        return str(blocks[-1]).strip()
    return text.strip()


def run_zero_shot(llm: OpenAICompatibleLLM, task: dict[str, Any]) -> dict[str, Any]:
    prompt = (
        f"{task['instruct_prompt']}\n\n"
        f"Return a single complete Python code block defining `{task['entry_point']}` "
        "with all required imports."
    )
    resp = llm.complete(
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert Python engineer. Output clean, self-contained Python code."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        tools=None,
        temperature=0.0,
        max_tokens=2048,
    )
    code = extract_python_code(resp.content)
    passed, detail = grade_solution(code, task["test"])
    return {
        "task_id": task["task_id"],
        "passed": passed,
        "prompt_tokens": resp.usage.prompt_tokens,
        "completion_tokens": resp.usage.completion_tokens,
        "total_tokens": resp.usage.total_tokens,
        "latency_ms": resp.usage.latency_ms,
        "error_tail": "" if passed else _sanitize_error_tail(detail[-240:]),
    }


def run_agent_tdd(
    config: AgentConfig, llm: OpenAICompatibleLLM, task: dict[str, Any]
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="bcb_agent_") as td:
        repo_dir = Path(td)
        (repo_dir / "solution.py").write_text(
            f"# Implement `{task['entry_point']}` here.\n",
            encoding="utf-8",
        )
        (repo_dir / "test_agent.py").write_text(
            f"# Write thorough pytest unit tests for `{task['entry_point']}` from solution.py.\n"
            "from solution import *\n\n"
            "def test_placeholder() -> None:\n"
            "    assert False, 'Replace with real tests'\n",
            encoding="utf-8",
        )

        agent_task = (
            f"Implement the following specification in `solution.py` "
            f"(defining `{task['entry_point']}`):\n\n"
            f"{task['instruct_prompt']}\n\n"
            "Requirements:\n"
            "1. Edit `solution.py` with the full, clean implementation "
            "(including all stdlib imports).\n"
            "2. Replace `test_agent.py` with thorough pytest unit tests "
            "covering normal cases and edge cases.\n"
            "3. Run `run_tests` to verify your implementation in the sandbox "
            "and fix any bugs until tests pass."
        )

        # Solve via CodingAgent and read final solution.py from the workspace for held-out grading.
        agent = CodingAgent(config=config, llm=llm)
        t0 = time.perf_counter()
        from coding_agent.sandbox import WorkspaceSandbox

        with WorkspaceSandbox(
            source_repo=repo_dir,
            test_command=config.test_command,
            command_timeout_sec=config.command_timeout_sec,
            max_output_chars=config.max_output_chars,
        ) as sb:
            trace = agent.solve_in_sandbox(sb, task=agent_task)
            final_code = (sb.workspace_root / "solution.py").read_text(encoding="utf-8")

        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        passed, detail = grade_solution(final_code, task["test"])
        return {
            "task_id": task["task_id"],
            "passed": passed,
            "self_tests_passed": trace.tests_passed,
            "status": trace.status,
            "steps": len(trace.steps),
            "prompt_tokens": trace.total_prompt_tokens,
            "completion_tokens": trace.total_completion_tokens,
            "total_tokens": trace.total_tokens,
            "cache_hit_tokens": trace.total_cache_hit_tokens,
            "cache_hit_rate": trace.prefix_cache_hit_rate,
            "latency_ms": wall_ms,
            "error_tail": "" if passed else _sanitize_error_tail(detail[-240:]),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BigCodeBench-Hard stdlib ablation.")
    parser.add_argument(
        "--limit", type=int, default=28, help="Number of runnable tasks to evaluate."
    )
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument(
        "--check-only", action="store_true", help="Only verify canonical_solution compatibility."
    )
    args = parser.parse_args()

    load_dotenv()
    all_stdlib = fetch_stdlib_tasks()
    runnable = filter_runnable_tasks(all_stdlib)
    print(
        f"BigCodeBench-Hard v0.1.2 stdlib-only: {len(all_stdlib)} total, "
        f"{len(runnable)} runnable on this OS."
    )
    if args.check_only:
        print("Runnable task_ids:", [t["task_id"] for t in runnable])
        return

    selected = runnable[: args.limit]
    config = AgentConfig(
        use_repo_map=False,
        context_policy="full",
        max_steps=args.max_steps,
        require_test_verification=True,
        command_timeout_sec=20,
    )
    llm = OpenAICompatibleLLM(
        model=config.model,
        api_key=config.api_key or os.getenv("DEEPSEEK_API_KEY"),
        base_url=config.base_url,
    )

    zs_results: list[dict[str, Any]] = []
    ag_results: list[dict[str, Any]] = []

    for idx, task in enumerate(selected, start=1):
        zs = run_zero_shot(llm, task)
        ag = run_agent_tdd(config, llm, task)
        zs_results.append(zs)
        ag_results.append(ag)
        print(
            f"[{idx:2d}/{len(selected)}] {task['task_id']:17s} | "
            f"ZeroShot={'PASS' if zs['passed'] else 'FAIL'} ({zs['total_tokens']:4d} tok) | "
            f"AgentTDD={'PASS' if ag['passed'] else 'FAIL'} "
            f"(steps={ag['steps']}, tok={ag['total_tokens']:5d}, cache={ag['cache_hit_rate']:.0%})"
        )

    zs_pass = sum(1 for r in zs_results if r["passed"])
    ag_pass = sum(1 for r in ag_results if r["passed"])
    n = len(selected)
    summary = {
        "benchmark": "bigcode/bigcodebench-hard (v0.1.2, Instruct, stdlib-only, OS-verified)",
        "model": config.model,
        "agent_context_policy": config.context_policy,
        "agent_use_repo_map": config.use_repo_map,
        "agent_max_steps": config.max_steps,
        "num_tasks": n,
        "zero_shot": {
            "pass_at_1": round(zs_pass / n, 4),
            "passed": zs_pass,
            "avg_tokens": round(sum(r["total_tokens"] for r in zs_results) / n, 1),
            "avg_latency_ms": round(sum(r["latency_ms"] for r in zs_results) / n, 1),
        },
        "agent_tdd": {
            "pass_at_1": round(ag_pass / n, 4),
            "passed": ag_pass,
            "avg_steps": round(sum(r["steps"] for r in ag_results) / n, 2),
            "avg_tokens": round(sum(r["total_tokens"] for r in ag_results) / n, 1),
            "avg_cache_hit_rate": round(sum(r["cache_hit_rate"] for r in ag_results) / n, 4),
            "avg_latency_ms": round(sum(r["latency_ms"] for r in ag_results) / n, 1),
        },
        "zero_shot_details": zs_results,
        "agent_tdd_details": ag_results,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith("_details")}, indent=2))


if __name__ == "__main__":
    main()
