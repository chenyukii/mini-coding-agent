"""Native ReAct / Tool-Use Coding Agent loop with reliability guards and TDD verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from coding_agent.config import AgentConfig
from coding_agent.context import ContextManager, build_static_prefix
from coding_agent.llm import LLMClient, OpenAICompatibleLLM, ToolCall
from coding_agent.repo_map import RepoMapBuilder
from coding_agent.sandbox import WorkspaceSandbox
from coding_agent.tools import ToolRegistry
from coding_agent.tracer import RunTrace, StepRecord, ToolExecutionRecord


def _call_signature(tc: ToolCall) -> str:
    return f"{tc.name}:{json.dumps(tc.arguments, sort_keys=True, ensure_ascii=False)}"


def _assistant_message(content: str, tool_calls: list[ToolCall]) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": tc.raw_arguments or json.dumps(tc.arguments, ensure_ascii=False),
                },
            }
            for tc in tool_calls
        ]
    return msg


class CodingAgent:
    """Autonomous test-driven coding agent operating on an isolated WorkspaceSandbox."""

    def __init__(self, config: AgentConfig, llm: LLMClient | None = None) -> None:
        self.config = config
        self.llm: LLMClient = llm or OpenAICompatibleLLM(
            model=config.model,
            api_key=config.api_key,
            base_url=config.base_url,
        )

    def solve(
        self,
        repo_path: Path,
        task: str,
        trace_path: Path | None = None,
    ) -> RunTrace:
        """Solve a coding/bug-fix task in an isolated sandbox and return the complete RunTrace."""
        with WorkspaceSandbox(
            source_repo=repo_path,
            test_command=self.config.test_command,
            command_timeout_sec=self.config.command_timeout_sec,
            max_output_chars=self.config.max_output_chars,
        ) as sandbox:
            return self.solve_in_sandbox(sandbox, task=task, trace_path=trace_path)

    def solve_in_sandbox(
        self,
        sandbox: WorkspaceSandbox,
        task: str,
        trace_path: Path | None = None,
    ) -> RunTrace:
        """Execute the agent loop inside a caller-managed WorkspaceSandbox."""
        tools = ToolRegistry(sandbox, repo_map_max_chars=self.config.repo_map_max_chars)
        openai_tools = tools.openai_tools()

        repo_map_text: str | None = None
        if self.config.use_repo_map:
            repo_map_text = RepoMapBuilder(sandbox.workspace_root).render(
                focus_query=task,
                max_files=self.config.repo_map_max_files,
                max_chars=self.config.repo_map_max_chars,
            )

        static_prefix = build_static_prefix(repo_map_text)
        task_message: dict[str, Any] = {"role": "user", "content": f"Task:\n{task}"}
        history: list[dict[str, Any]] = []

        context_mgr = ContextManager(
            policy=self.config.context_policy,
            keep_recent_observations=self.config.keep_recent_observations,
            summarizer_llm=(
                self.llm
                if self.config.context_policy in ("llm_summary", "episodic_compaction")
                else None
            ),
            compaction_token_threshold=self.config.compaction_token_threshold,
        )

        trace = RunTrace(
            task=task,
            repo_path=str(sandbox.source_repo),
            context_policy=self.config.context_policy,
            use_repo_map=self.config.use_repo_map,
            model=self.config.model,
        )

        recent_signatures: list[str] = []
        verification_nudged = False
        loop_nudged = False
        last_prompt_tokens = 0

        for step_idx in range(1, self.config.max_steps + 1):
            if trace.total_tokens + context_mgr.summary_tokens_used >= self.config.max_total_tokens:
                trace.status = "token_budget"
                break

            messages = context_mgr.prepare_messages(
                static_prefix,
                task_message,
                history,
                last_prompt_tokens=last_prompt_tokens,
            )
            response = self.llm.complete(
                messages=messages,
                tools=openai_tools,
                temperature=self.config.temperature,
                max_tokens=self.config.max_completion_tokens,
            )
            last_prompt_tokens = response.usage.prompt_tokens

            history.append(_assistant_message(response.content, response.tool_calls))

            # No tool calls -> model wants to finish.
            if not response.tool_calls:
                step_rec = StepRecord(
                    step=step_idx,
                    assistant_content=response.content,
                    usage=response.usage,
                )
                if (
                    self.config.require_test_verification
                    and not verification_nudged
                    and (tools.last_test_result is None or not tools.last_test_result.passed)
                ):
                    verification_nudged = True
                    step_rec.note = "verification_nudge"
                    trace.add_step(step_rec)
                    reason = (
                        "you have not run tests yet"
                        if tools.last_test_result is None
                        else "the last test run did not pass"
                    )
                    history.append(
                        {
                            "role": "user",
                            "content": (
                                f"Before finishing, please call run_tests because {reason}. "
                                "Fix any remaining failures and verify."
                            ),
                        }
                    )
                    continue

                trace.add_step(step_rec)
                trace.final_answer = response.content
                break

            # Execute each requested tool call and append proper role="tool" observations.
            exec_records: list[ToolExecutionRecord] = []
            step_sigs: list[str] = []
            for tc in response.tool_calls:
                if tc.parse_error:
                    result_text = f"Error: {tc.parse_error}"
                else:
                    result_text = tools.execute(tc.name, tc.arguments)
                step_sigs.append(_call_signature(tc))
                exec_records.append(
                    ToolExecutionRecord(
                        call_id=tc.id,
                        name=tc.name,
                        arguments=tc.arguments,
                        result_chars=len(result_text),
                        result_preview=result_text[:200],
                    )
                )
                history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": result_text,
                    }
                )

            step_rec = StepRecord(
                step=step_idx,
                assistant_content=response.content,
                tool_executions=exec_records,
                usage=response.usage,
            )

            # Loop / stagnation guard: detect repeated identical tool calls.
            recent_signatures.extend(step_sigs)
            repeated = (
                len(recent_signatures) >= self.config.max_repeated_calls
                and len(set(recent_signatures[-self.config.max_repeated_calls :])) == 1
            )
            if repeated:
                if not loop_nudged:
                    loop_nudged = True
                    step_rec.note = "loop_nudge"
                    trace.add_step(step_rec)
                    history.append(
                        {
                            "role": "user",
                            "content": (
                                "You repeated the exact same tool call multiple times without "
                                "progress. Inspect a different file/line, try a new hypothesis, "
                                "or rollback."
                            ),
                        }
                    )
                    recent_signatures.clear()
                    continue
                step_rec.note = "loop_stopped"
                trace.add_step(step_rec)
                trace.status = "loop_stopped"
                break

            trace.add_step(step_rec)
        else:
            if trace.status == "running":
                trace.status = "max_steps"

        # Final authoritative verification in the isolated sandbox.
        final_test = sandbox.run_tests()
        trace.tests_passed = final_test.passed
        trace.patch_diff = sandbox.get_unified_diff()
        trace.summary_tokens = context_mgr.summary_tokens_used
        trace.compaction_count = context_mgr.compaction_count
        trace.messages = [*static_prefix, task_message, *history]

        if trace.tests_passed:
            trace.status = "solved"
        elif trace.status == "running":
            trace.status = "failed"

        if trace_path is not None:
            trace.save_jsonl(trace_path)

        return trace
