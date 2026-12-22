"""Structured JSONL trajectory recorder and SFT/RLVR trajectory exporter."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from coding_agent.llm import LLMUsage


class ToolExecutionRecord(BaseModel):
    """Single tool invocation and its truncated result."""

    call_id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_chars: int = 0
    result_preview: str = ""


class StepRecord(BaseModel):
    """Structured record of one agent loop iteration."""

    step: int
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    assistant_content: str = ""
    tool_executions: list[ToolExecutionRecord] = Field(default_factory=list)
    usage: LLMUsage = Field(default_factory=LLMUsage)
    note: str | None = None


class RunTrace(BaseModel):
    """Complete execution trace and aggregated metrics for a single solve() run."""

    task: str
    repo_path: str
    context_policy: str
    use_repo_map: bool
    model: str
    status: str = "running"  # "solved" | "failed" | "max_steps" | "token_budget" | "loop_stopped"
    final_answer: str = ""
    tests_passed: bool = False
    patch_diff: str = ""
    steps: list[StepRecord] = Field(default_factory=list)
    messages: list[dict[str, Any]] = Field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_cache_hit_tokens: int = 0
    total_cache_miss_tokens: int = 0
    summary_tokens: int = 0
    compaction_count: int = 0
    total_latency_ms: float = 0.0

    @property
    def grand_total_tokens(self) -> int:
        return self.total_tokens + self.summary_tokens

    @property
    def prefix_cache_hit_rate(self) -> float:
        if self.total_prompt_tokens <= 0:
            return 0.0
        return round(self.total_cache_hit_tokens / self.total_prompt_tokens, 4)

    def add_step(self, record: StepRecord) -> None:
        self.steps.append(record)
        self.total_prompt_tokens += record.usage.prompt_tokens
        self.total_completion_tokens += record.usage.completion_tokens
        self.total_tokens += record.usage.total_tokens
        self.total_cache_hit_tokens += record.usage.prompt_cache_hit_tokens
        self.total_cache_miss_tokens += record.usage.prompt_cache_miss_tokens
        self.total_latency_ms = round(self.total_latency_ms + record.usage.latency_ms, 2)

    def save_jsonl(self, path: Path) -> None:
        """Write trace header + per-step records + final summary as JSONL."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            header = {
                "type": "header",
                "task": self.task,
                "repo_path": self.repo_path,
                "model": self.model,
                "context_policy": self.context_policy,
                "use_repo_map": self.use_repo_map,
            }
            fh.write(json.dumps(header, ensure_ascii=False) + "\n")
            for step in self.steps:
                fh.write(
                    json.dumps({"type": "step", **step.model_dump()}, ensure_ascii=False) + "\n"
                )
            summary = {
                "type": "summary",
                "status": self.status,
                "tests_passed": self.tests_passed,
                "num_steps": len(self.steps),
                "total_prompt_tokens": self.total_prompt_tokens,
                "total_completion_tokens": self.total_completion_tokens,
                "total_tokens": self.total_tokens,
                "grand_total_tokens": self.grand_total_tokens,
                "total_cache_hit_tokens": self.total_cache_hit_tokens,
                "total_cache_miss_tokens": self.total_cache_miss_tokens,
                "prefix_cache_hit_rate": self.prefix_cache_hit_rate,
                "summary_tokens": self.summary_tokens,
                "compaction_count": self.compaction_count,
                "total_latency_ms": self.total_latency_ms,
                "final_answer": self.final_answer,
                "patch_diff": self.patch_diff,
            }
            fh.write(json.dumps(summary, ensure_ascii=False) + "\n")

    def export_sft_trajectory(self) -> dict[str, Any]:
        """Export chat trajectory with explicit loss_mask (assistant=1, tool/system/user=0)."""
        annotated_messages: list[dict[str, Any]] = []
        for msg in self.messages:
            role = msg.get("role", "")
            annotated_messages.append(
                {
                    **msg,
                    "loss_mask": 1 if role == "assistant" else 0,
                }
            )
        return {
            "task": self.task,
            "reward": 1.0 if self.tests_passed else 0.0,
            "status": self.status,
            "messages": annotated_messages,
        }

    def save_sft_trajectory(self, path: Path) -> None:
        """Save the SFT/RLVR trajectory with explicit loss_mask as formatted JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.export_sft_trajectory()
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_jsonl_summary(path: Path) -> dict[str, Any]:
    """Read header, step count, and summary from a saved JSONL trace file."""
    header: dict[str, Any] = {}
    summary: dict[str, Any] = {}
    steps: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        kind = item.get("type")
        if kind == "header":
            header = item
        elif kind == "step":
            steps.append(item)
        elif kind == "summary":
            summary = item
    return {"header": header, "steps": steps, "summary": summary}
