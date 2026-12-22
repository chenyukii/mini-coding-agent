"""Multi-file repository bug-fix ablation runner (single-source: imports CodingAgent).

Runs 5 controlled same-backbone (DeepSeek-Chat, temperature=0.0) ablation arms
across the 12 multi-file Python repository tasks (8 single-module + 4 coupled multi-file):
  1. no_repo_map_full:        use_repo_map=False, context_policy="full"
  2. repo_map_full:           use_repo_map=True,  context_policy="full"
  3. repo_map_obs_masking:    use_repo_map=True,  context_policy="observation_masking" (K=2)
  4. repo_map_llm_summary:    use_repo_map=True,  context_policy="llm_summary" (K=2)
  5. repo_map_episodic:       use_repo_map=True,  context_policy="episodic_compaction" (T=5500, K=2)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Support both `python -m eval.run_repo_ablation` and `python eval/run_repo_ablation.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

from coding_agent.agent import CodingAgent
from coding_agent.config import AgentConfig, ContextPolicy
from coding_agent.llm import OpenAICompatibleLLM
from coding_agent.sandbox import WorkspaceSandbox
from eval.repo_tasks import RepoBugTask, build_repo_tasks, materialize_task

RESULTS_PATH = Path(__file__).parent / "results" / "repo_ablation_results.json"


def verify_all_tasks_fail_initially(tasks: list[RepoBugTask]) -> None:
    """Sanity-check that every task's test suite fails before agent intervention."""
    for task in tasks:
        with tempfile.TemporaryDirectory(prefix="verify_bug_") as td:
            repo_dir = Path(td)
            materialize_task(task, repo_dir)
            with WorkspaceSandbox(repo_dir, test_command="pytest -q") as sb:
                res = sb.run_tests()
                if res.passed:
                    raise RuntimeError(
                        f"Task {task.task_id} passed without fix! Invalid benchmark task."
                    )


def run_arm(
    arm_name: str,
    tasks: list[RepoBugTask],
    use_repo_map: bool,
    context_policy: ContextPolicy,
    keep_recent: int,
    max_steps: int,
    compaction_threshold: int = 5500,
) -> dict[str, Any]:
    config = AgentConfig(
        use_repo_map=use_repo_map,
        context_policy=context_policy,
        keep_recent_observations=keep_recent,
        compaction_token_threshold=compaction_threshold,
        max_steps=max_steps,
        require_test_verification=True,
        command_timeout_sec=20,
    )
    llm = OpenAICompatibleLLM(
        model=config.model,
        api_key=config.api_key or os.getenv("DEEPSEEK_API_KEY"),
        base_url=config.base_url,
    )
    agent = CodingAgent(config=config, llm=llm)

    details: list[dict[str, Any]] = []
    for idx, task in enumerate(tasks, start=1):
        with tempfile.TemporaryDirectory(prefix=f"repo_{task.task_id}_") as td:
            repo_dir = Path(td)
            materialize_task(task, repo_dir)
            t0 = time.perf_counter()
            trace = agent.solve(repo_path=repo_dir, task=task.description)
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        rec = {
            "task_id": task.task_id,
            "solved": trace.tests_passed,
            "status": trace.status,
            "steps": len(trace.steps),
            "prompt_tokens": trace.total_prompt_tokens,
            "completion_tokens": trace.total_completion_tokens,
            "summary_tokens": trace.summary_tokens,
            "compaction_count": trace.compaction_count,
            "total_tokens": trace.grand_total_tokens,
            "cache_hit_tokens": trace.total_cache_hit_tokens,
            "cache_miss_tokens": trace.total_cache_miss_tokens,
            "cache_hit_rate": trace.prefix_cache_hit_rate,
            "latency_ms": wall_ms,
        }
        details.append(rec)
        print(
            f"  [{arm_name:20s}] {idx}/{len(tasks)} {task.task_id:34s} | "
            f"{'SOLVED' if rec['solved'] else 'FAILED'} | steps={rec['steps']:2d} | "
            f"prompt={rec['prompt_tokens']:6d} | cache={rec['cache_hit_rate']:5.1%} | "
            f"uncached={rec['cache_miss_tokens']:5d}"
        )

    n = len(details)
    solved = sum(1 for d in details if d["solved"])
    total_prompt = sum(d["prompt_tokens"] for d in details)
    total_cache_hit = sum(d["cache_hit_tokens"] for d in details)
    return {
        "arm": arm_name,
        "use_repo_map": use_repo_map,
        "context_policy": context_policy,
        "keep_recent_observations": keep_recent,
        "resolve_rate": round(solved / n, 4),
        "solved": solved,
        "total": n,
        "avg_steps": round(sum(d["steps"] for d in details) / n, 2),
        "avg_prompt_tokens": round(total_prompt / n, 1),
        "avg_uncached_prompt_tokens": round(sum(d["cache_miss_tokens"] for d in details) / n, 1),
        "avg_total_tokens": round(sum(d["total_tokens"] for d in details) / n, 1),
        "avg_summary_tokens": round(sum(d["summary_tokens"] for d in details) / n, 1),
        "avg_compactions": round(sum(d["compaction_count"] for d in details) / n, 2),
        "overall_cache_hit_rate": round(total_cache_hit / total_prompt, 4) if total_prompt else 0.0,
        "avg_latency_ms": round(sum(d["latency_ms"] for d in details) / n, 1),
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-file repo bug-fix ablations.")
    parser.add_argument("--keep-recent", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=15)
    parser.add_argument("--compaction-threshold", type=int, default=5500)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    load_dotenv()
    tasks = build_repo_tasks()
    verify_all_tasks_fail_initially(tasks)
    print(f"Verified all {len(tasks)} multi-file repo tasks fail before agent intervention.")
    if args.verify_only:
        return

    arms = [
        ("no_repo_map_full", False, "full"),
        ("repo_map_full", True, "full"),
        ("repo_map_obs_masking", True, "observation_masking"),
        ("repo_map_llm_summary", True, "llm_summary"),
        ("repo_map_episodic", True, "episodic_compaction"),
    ]
    results = []
    for name, use_rm, policy in arms:
        print(f"\n=== Running arm: {name} ===")
        res = run_arm(
            arm_name=name,
            tasks=tasks,
            use_repo_map=use_rm,
            context_policy=policy,  # type: ignore[arg-type]
            keep_recent=args.keep_recent,
            max_steps=args.max_steps,
            compaction_threshold=args.compaction_threshold,
        )
        results.append(res)

    payload = {
        "benchmark": (
            f"Multi-File Commerce Repo Bug-Fix Suite "
            f"(9 files, {len(tasks)} tasks: 8 single-module + 4 coupled multi-file)"
        ),
        "model": AgentConfig().model,
        "max_steps": args.max_steps,
        "keep_recent_observations": args.keep_recent,
        "compaction_token_threshold": args.compaction_threshold,
        "arms": results,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== MULTI-FILE REPO ABLATION SUMMARY ===")
    for r in results:
        print(
            f"{r['arm']:22s} | Resolve={r['solved']}/{r['total']} ({r['resolve_rate']:.1%}) | "
            f"Steps={r['avg_steps']:4.2f} | PromptTok={r['avg_prompt_tokens']:7.1f} | "
            f"CacheHit={r['overall_cache_hit_rate']:5.1%} | "
            f"Uncached={r['avg_uncached_prompt_tokens']:6.1f} | "
            f"Compact={r['avg_compactions']:4.2f} | TotalTok={r['avg_total_tokens']:7.1f}"
        )


if __name__ == "__main__":
    main()
