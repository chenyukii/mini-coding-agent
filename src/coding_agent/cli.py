"""CLI entry point for mini-coding-agent."""

from __future__ import annotations

from pathlib import Path

import click
from dotenv import load_dotenv

from coding_agent.agent import CodingAgent
from coding_agent.config import AgentConfig, ContextPolicy
from coding_agent.tracer import load_jsonl_summary


@click.group()
def main() -> None:
    """mini-coding-agent: test-driven Coding Agent with AST Repo Map & Context Engineering."""


@main.command()
@click.option(
    "--repo", type=click.Path(exists=True, file_okay=False, path_type=Path), required=True
)
@click.option("--task", type=str, required=True, help="Bug report or coding task description.")
@click.option("--test-cmd", type=str, default="pytest -q", show_default=True)
@click.option(
    "--context-policy",
    type=click.Choice(["full", "observation_masking", "llm_summary", "episodic_compaction"]),
    default="full",
    show_default=True,
)
@click.option("--compaction-threshold", type=int, default=12000, show_default=True)
@click.option("--no-repo-map", is_flag=True, help="Disable AST PageRank Repo Map injection.")
@click.option("--max-steps", type=int, default=15, show_default=True)
@click.option("--trace-out", type=click.Path(path_type=Path), default=None)
@click.option("--sft-out", type=click.Path(path_type=Path), default=None)
@click.option("--patch-out", type=click.Path(path_type=Path), default=None)
def solve(
    repo: Path,
    task: str,
    test_cmd: str,
    context_policy: ContextPolicy,
    compaction_threshold: int,
    no_repo_map: bool,
    max_steps: int,
    trace_out: Path | None,
    sft_out: Path | None,
    patch_out: Path | None,
) -> None:
    """Solve a coding task in an isolated sandbox copy of REPO."""
    load_dotenv()
    config = AgentConfig(
        test_command=test_cmd,
        context_policy=context_policy,
        compaction_token_threshold=compaction_threshold,
        use_repo_map=not no_repo_map,
        max_steps=max_steps,
    )
    agent = CodingAgent(config=config)
    trace = agent.solve(repo_path=repo, task=task, trace_path=trace_out)

    click.echo(f"Status:            {trace.status}")
    click.echo(f"Tests passed:      {trace.tests_passed}")
    click.echo(f"Steps:             {len(trace.steps)}")
    click.echo(
        f"Tokens:            total={trace.grand_total_tokens:,} "
        f"(prompt={trace.total_prompt_tokens:,}, completion={trace.total_completion_tokens:,}, "
        f"summary={trace.summary_tokens:,}, "
        f"cache_hit={trace.total_cache_hit_tokens:,} [{trace.prefix_cache_hit_rate:.1%}])"
    )
    if trace.compaction_count:
        click.echo(f"Compactions:       {trace.compaction_count}")
    click.echo(f"Latency:           {trace.total_latency_ms / 1000:.2f}s")

    if sft_out is not None:
        trace.save_sft_trajectory(sft_out)
        click.echo(f"SFT trajectory:    {sft_out}")

    if patch_out is not None and trace.patch_diff:
        patch_out.parent.mkdir(parents=True, exist_ok=True)
        patch_out.write_text(trace.patch_diff, encoding="utf-8")
        click.echo(f"Patch written to:  {patch_out}")
    elif trace.patch_diff:
        click.echo("\n--- Unified Diff ---\n" + trace.patch_diff)


@main.command("inspect-trace")
@click.argument("trace_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def inspect_trace(trace_file: Path) -> None:
    """Print a concise summary of a saved JSONL trajectory file."""
    data = load_jsonl_summary(trace_file)
    header = data["header"]
    summary = data["summary"]
    steps = data["steps"]

    click.echo(f"Repo:    {header.get('repo_path')}")
    click.echo(
        f"Model:   {header.get('model')} | policy={header.get('context_policy')} "
        f"| repo_map={header.get('use_repo_map')}"
    )
    click.echo(
        f"Status:  {summary.get('status')} | tests_passed={summary.get('tests_passed')} "
        f"| steps={len(steps)}"
    )
    click.echo(
        f"Tokens:  total={summary.get('grand_total_tokens', summary.get('total_tokens', 0)):,} | "
        f"prompt={summary.get('total_prompt_tokens', 0):,} | "
        f"cache_hit_rate={summary.get('prefix_cache_hit_rate', 0.0):.1%}"
    )
    for st in steps:
        tools = [t["name"] for t in st.get("tool_executions", [])]
        note = f" [{st['note']}]" if st.get("note") else ""
        click.echo(
            f"  Step {st['step']:2d}: tools={tools} prompt_tok={st['usage']['prompt_tokens']}{note}"
        )
