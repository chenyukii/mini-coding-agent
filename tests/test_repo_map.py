"""Tests for AST symbol indexing and PageRank Repo Map ranking."""

from __future__ import annotations

from pathlib import Path

from coding_agent.repo_map import RepoMapBuilder


def _build_sample_repo(root: Path) -> None:
    (root / "core.py").write_text(
        '"""Core math helpers."""\n\n'
        "class Ledger:\n"
        '    """Tracks account balances."""\n'
        "    def compute_balance(self, entries: list[int]) -> int:\n"
        "        return sum(entries)\n\n"
        "def normalize_amount(value: float) -> float:\n"
        "    return round(value, 2)\n",
        encoding="utf-8",
    )
    (root / "service_a.py").write_text(
        "from core import Ledger, normalize_amount\n\n"
        "def run_a(nums: list[int]) -> float:\n"
        "    return normalize_amount(Ledger().compute_balance(nums))\n",
        encoding="utf-8",
    )
    (root / "service_b.py").write_text(
        "from core import Ledger, normalize_amount\n\n"
        "def run_b(nums: list[int]) -> float:\n"
        "    return normalize_amount(Ledger().compute_balance(nums))\n",
        encoding="utf-8",
    )
    (root / "unused_leaf.py").write_text(
        "def standalone_helper(x: int) -> int:\n    return x + 1\n",
        encoding="utf-8",
    )


def test_pagerank_ranks_referenced_core_module_first(tmp_path: Path) -> None:
    _build_sample_repo(tmp_path)
    builder = RepoMapBuilder(tmp_path)
    indices = builder.scan_files()
    ranked = builder.rank_files(indices)

    assert len(ranked) == 4
    # core.py is referenced by both service_a and service_b, so it must rank #1
    assert ranked[0][0].rel_path == "core.py"


def test_query_personalization_boosts_matching_symbol(tmp_path: Path) -> None:
    _build_sample_repo(tmp_path)
    builder = RepoMapBuilder(tmp_path)
    indices = builder.scan_files()
    ranked = builder.rank_files(indices, focus_query="Fix bug in standalone_helper")

    assert ranked[0][0].rel_path == "unused_leaf.py"


def test_render_respects_character_budget(tmp_path: Path) -> None:
    _build_sample_repo(tmp_path)
    rendered = RepoMapBuilder(tmp_path).render(max_chars=260)

    assert "core.py" in rendered
    assert "truncated to budget" in rendered
    assert len(rendered) <= 320
