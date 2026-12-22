"""Prompt layering and context compression strategies.

Supports: full, observation_masking, llm_summary, and episodic_compaction.
"""

from __future__ import annotations

import json
from typing import Any

from coding_agent.config import ContextPolicy
from coding_agent.llm import LLMClient

SYSTEM_PROMPT = """You are a precise software engineering agent inside an isolated Python sandbox.

Workflow:
1. Locate the relevant files and symbols using the Repository Map, search_code, and read_file.
2. Reproduce or inspect the failing behavior with run_tests before editing.
3. Make minimal, root-cause edits with edit_file (exact Search/Replace blocks).
4. Re-run run_tests after editing to confirm all tests pass without regressions.
5. If an edit worsens failures, use rollback to restore a clean snapshot.

Rules:
- Never guess file contents or line numbers; inspect with read_file first.
- Keep edits minimal and idiomatic.
- When all relevant tests pass, stop calling tools and provide a concise final summary."""


def build_static_prefix(repo_map_text: str | None = None) -> list[dict[str, Any]]:
    """Build the cache-stable static prefix (System Prompt + optional initial Repo Map)."""
    content = SYSTEM_PROMPT
    if repo_map_text:
        content = f"{SYSTEM_PROMPT}\n\n## Initial Repository Map\n{repo_map_text}"
    return [{"role": "system", "content": content}]


def _estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Rough deterministic token estimate (~4 chars/token) for compaction triggers."""
    total_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
    return max(1, total_chars // 4)


class ContextManager:
    """Applies configurable history compression while keeping the static prefix intact."""

    def __init__(
        self,
        policy: ContextPolicy = "full",
        keep_recent_observations: int = 3,
        summarizer_llm: LLMClient | None = None,
        compaction_token_threshold: int = 12_000,
    ) -> None:
        self.policy = policy
        self.keep_recent_observations = keep_recent_observations
        self._summarizer_llm = summarizer_llm
        self.compaction_token_threshold = compaction_token_threshold
        self._cached_summary: str | None = None
        self._summarized_up_to: int = 0
        self._compacted_up_to: int = 0
        self._compacted_summary: str | None = None
        self._just_compacted: bool = False
        self.compaction_count: int = 0
        self.summary_tokens_used: int = 0

    def prepare_messages(
        self,
        static_prefix: list[dict[str, Any]],
        task_message: dict[str, Any],
        history: list[dict[str, Any]],
        last_prompt_tokens: int = 0,
    ) -> list[dict[str, Any]]:
        """Assemble the messages list for the next LLM call under the active context policy."""
        if self.policy == "full" or not history:
            return [*static_prefix, task_message, *history]

        if self.policy == "observation_masking":
            return [*static_prefix, task_message, *self._mask_observations(history)]

        if self.policy == "llm_summary":
            return [*static_prefix, task_message, *self._summarize_history(history)]

        if self.policy == "episodic_compaction":
            return self._episodic_compact(
                static_prefix=static_prefix,
                task_message=task_message,
                history=history,
                last_prompt_tokens=last_prompt_tokens,
            )

        return [*static_prefix, task_message, *history]

    def _episodic_compact(
        self,
        static_prefix: list[dict[str, Any]],
        task_message: dict[str, Any],
        history: list[dict[str, Any]],
        last_prompt_tokens: int = 0,
    ) -> list[dict[str, Any]]:
        """Stay append-only to preserve KV prefix cache; compact once per threshold crossing."""

        def _assemble() -> list[dict[str, Any]]:
            if self._compacted_up_to == 0:
                return [*static_prefix, task_message, *history]
            summary_msg: dict[str, Any] = {
                "role": "user",
                "content": (
                    f"[Episodic Working Memory Checkpoint covering first "
                    f"{self._compacted_up_to} messages]\n{self._compacted_summary}"
                ),
            }
            return [*static_prefix, task_message, summary_msg, *history[self._compacted_up_to :]]

        view = _assemble()
        est_tokens = _estimate_tokens(view)
        if last_prompt_tokens > 0 and not self._just_compacted:
            trigger_tokens = max(last_prompt_tokens, est_tokens)
        else:
            trigger_tokens = est_tokens

        if trigger_tokens < self.compaction_token_threshold:
            self._just_compacted = False
            return view

        assistant_indices = [
            i
            for i in range(self._compacted_up_to, len(history))
            if history[i].get("role") == "assistant"
        ]
        if len(assistant_indices) <= self.keep_recent_observations:
            self._just_compacted = False
            return view

        split_idx = assistant_indices[-self.keep_recent_observations]
        chunk: list[dict[str, Any]] = []
        if self._compacted_summary:
            chunk.append({"role": "user", "content": f"Prior summary:\n{self._compacted_summary}"})
        chunk.extend(history[self._compacted_up_to : split_idx])

        self._compacted_summary = self._build_summary(chunk)
        self._compacted_up_to = split_idx
        self.compaction_count += 1
        self._just_compacted = True
        return _assemble()

    def _mask_observations(self, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Keep assistant actions verbatim; replace older tool outputs with placeholders."""
        tool_indices = [i for i, msg in enumerate(history) if msg.get("role") == "tool"]
        if len(tool_indices) <= self.keep_recent_observations:
            return list(history)

        cutoff_set = set(tool_indices[: -self.keep_recent_observations])
        masked: list[dict[str, Any]] = []
        for idx, msg in enumerate(history):
            if idx in cutoff_set:
                raw_content = str(msg.get("content", ""))
                tool_name = str(msg.get("name", "tool"))
                first_line = raw_content.splitlines()[0][:100] if raw_content else ""
                placeholder = (
                    f"[observation masked: {tool_name} output ({len(raw_content):,} chars) — "
                    f"first line: {first_line!r}]"
                )
                masked.append({**msg, "content": placeholder})
            else:
                masked.append(msg)
        return masked

    def _summarize_history(self, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Summarize older turns into a working-memory note while keeping recent turns verbatim."""
        # Group by assistant-turn boundaries so tool_calls and their tool responses never split.
        assistant_indices = [i for i, msg in enumerate(history) if msg.get("role") == "assistant"]
        if len(assistant_indices) <= self.keep_recent_observations:
            return list(history)

        split_idx = assistant_indices[-self.keep_recent_observations]
        older = history[:split_idx]
        recent = history[split_idx:]

        if split_idx > self._summarized_up_to:
            self._cached_summary = self._build_summary(older)
            self._summarized_up_to = split_idx

        summary_msg: dict[str, Any] = {
            "role": "user",
            "content": (
                f"[Working Memory Summary of earlier {len(older)} messages]\n{self._cached_summary}"
            ),
        }
        return [summary_msg, *recent]

    def _build_summary(self, older_messages: list[dict[str, Any]]) -> str:
        digest_lines: list[str] = []
        for msg in older_messages:
            role = msg.get("role", "")
            if role == "assistant":
                tcs = msg.get("tool_calls") or []
                names = [tc.get("function", {}).get("name", "?") for tc in tcs]
                text = str(msg.get("content") or "").strip()[:160]
                digest_lines.append(f"ASSISTANT(tools={names}): {text}")
            elif role == "tool":
                name = msg.get("name", "tool")
                text = str(msg.get("content") or "").strip()[:220]
                digest_lines.append(f"TOOL({name}): {text}")
            else:
                digest_lines.append(f"{role.upper()}: {str(msg.get('content') or '')[:160]}")

        digest = "\n".join(digest_lines)
        if self._summarizer_llm is None:
            return digest[:1500]

        prompt = (
            "Summarize the earlier coding-agent steps into a concise working memory note "
            "(under 180 words) covering: files inspected, root cause hypotheses, edits attempted, "
            "and latest test error.\n\n"
            f"{digest[:4000]}"
        )
        resp = self._summarizer_llm.complete(
            messages=[{"role": "user", "content": prompt}],
            tools=None,
            temperature=0.0,
            max_tokens=300,
        )
        self.summary_tokens_used += resp.usage.total_tokens
        return resp.content.strip() or digest[:1500]
