"""Configuration models and ablation switches for mini-coding-agent."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field

ContextPolicy = Literal["full", "observation_masking", "llm_summary", "episodic_compaction"]


class AgentConfig(BaseModel):
    """Single-source configuration controlling agent behavior and ablations."""

    # Model & API settings
    model: str = Field(default_factory=lambda: os.getenv("CODING_AGENT_MODEL", "deepseek-chat"))
    base_url: str | None = Field(
        default_factory=lambda: os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    )
    api_key: str | None = Field(
        default_factory=lambda: os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    )
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_completion_tokens: int = Field(default=2048, ge=128)

    # Localization & Context Engineering ablations
    use_repo_map: bool = Field(
        default=True,
        description="Inject an AST PageRank Repo Map into the static prompt prefix.",
    )
    repo_map_max_chars: int = Field(default=6000, ge=500)
    repo_map_max_files: int = Field(default=20, ge=1)
    context_policy: ContextPolicy = Field(
        default="full",
        description=(
            "History compression strategy: full, observation_masking, llm_summary, "
            "or episodic_compaction."
        ),
    )
    keep_recent_observations: int = Field(
        default=3,
        ge=1,
        description="Number of recent tool-observation turns kept verbatim when compressing.",
    )
    compaction_token_threshold: int = Field(
        default=12_000,
        ge=500,
        description=(
            "Prompt token threshold that triggers a single episodic compaction checkpoint "
            "under context_policy='episodic_compaction'."
        ),
    )

    # Reliability & Safety limits
    max_steps: int = Field(default=15, ge=1)
    max_total_tokens: int = Field(default=80_000, ge=1000)
    max_repeated_calls: int = Field(default=3, ge=2)
    require_test_verification: bool = Field(
        default=True,
        description="Nudge the agent once if it tries to finish before tests pass.",
    )
    command_timeout_sec: int = Field(default=30, ge=1)
    max_output_chars: int = Field(default=6000, ge=500)
    test_command: str = Field(default="pytest -q")
