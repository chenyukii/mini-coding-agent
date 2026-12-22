"""AST-based repository symbol extractor and PageRank Repo Map builder."""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "dist",
    "build",
}

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


@dataclass(frozen=True)
class SymbolInfo:
    """A top-level class, function, or class method discovered via AST."""

    name: str
    kind: str  # "class" | "function" | "method"
    lineno: int
    signature: str
    doc: str = ""


@dataclass
class FileIndex:
    """Extracted definitions and symbol references for a single Python file."""

    rel_path: str
    symbols: list[SymbolInfo] = field(default_factory=list)
    references: set[str] = field(default_factory=set)
    line_count: int = 0


def _format_args(args: ast.arguments) -> str:
    parts: list[str] = []
    for arg in args.posonlyargs:
        parts.append(arg.arg)
    if args.posonlyargs:
        parts.append("/")
    for arg in args.args:
        parts.append(arg.arg)
    if args.vararg:
        parts.append(f"*{args.vararg.arg}")
    elif args.kwonlyargs:
        parts.append("*")
    for arg in args.kwonlyargs:
        parts.append(arg.arg)
    if args.kwarg:
        parts.append(f"**{args.kwarg.arg}")
    return ", ".join(parts)


def _first_doc_line(node: ast.AST) -> str:
    if not isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef, ast.ClassDef, ast.Module)):
        return ""
    doc = ast.get_docstring(node, clean=True)
    if not doc:
        return ""
    first = doc.splitlines()[0].strip()
    return first[:80]


def index_python_file(path: Path, rel_path: str) -> FileIndex | None:
    """Parse a Python file with AST and extract its symbol definitions and references."""
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError:
        return None

    symbols: list[SymbolInfo] = []
    defined_names: set[str] = set()

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            sig = f"{prefix} {node.name}({_format_args(node.args)})"
            symbols.append(
                SymbolInfo(
                    name=node.name,
                    kind="function",
                    lineno=node.lineno,
                    signature=sig,
                    doc=_first_doc_line(node),
                )
            )
            defined_names.add(node.name)
        elif isinstance(node, ast.ClassDef):
            bases = [ast.unparse(b) for b in node.bases] if node.bases else []
            base_str = f"({', '.join(bases)})" if bases else ""
            symbols.append(
                SymbolInfo(
                    name=node.name,
                    kind="class",
                    lineno=node.lineno,
                    signature=f"class {node.name}{base_str}",
                    doc=_first_doc_line(node),
                )
            )
            defined_names.add(node.name)
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    prefix = "async def" if isinstance(child, ast.AsyncFunctionDef) else "def"
                    sig = f"  {prefix} {child.name}({_format_args(child.args)})"
                    symbols.append(
                        SymbolInfo(
                            name=child.name,
                            kind="method",
                            lineno=child.lineno,
                            signature=sig,
                            doc=_first_doc_line(child),
                        )
                    )
                    defined_names.add(child.name)

    refs: set[str] = set()
    for walked in ast.walk(tree):
        if isinstance(walked, ast.Name) and isinstance(walked.ctx, ast.Load):
            refs.add(walked.id)
        elif isinstance(walked, ast.Attribute):
            refs.add(walked.attr)
        elif isinstance(walked, ast.ImportFrom):
            for alias in walked.names:
                refs.add(alias.name)
        elif isinstance(walked, ast.Import):
            for alias in walked.names:
                refs.add(alias.name.split(".")[0])

    return FileIndex(
        rel_path=rel_path,
        symbols=symbols,
        references=refs - defined_names,
        line_count=len(source.splitlines()),
    )


def _compute_pagerank(
    nodes: list[str],
    edges: dict[str, dict[str, float]],
    personalization: dict[str, float] | None = None,
    damping: float = 0.85,
    iterations: int = 25,
) -> dict[str, float]:
    """Run deterministic iterative PageRank over the file reference graph."""
    n = len(nodes)
    if n == 0:
        return {}

    if personalization:
        total_p = sum(personalization.values())
        base = (
            {node: personalization.get(node, 0.0) / total_p for node in nodes}
            if total_p > 0
            else {node: 1.0 / n for node in nodes}
        )
    else:
        base = {node: 1.0 / n for node in nodes}

    scores = dict(base)
    out_weights = {u: sum(edges.get(u, {}).values()) for u in nodes}

    for _ in range(iterations):
        dangling_mass = sum(scores[u] for u in nodes if out_weights[u] == 0.0)
        new_scores = {
            node: (1.0 - damping) * base[node] + damping * dangling_mass * base[node]
            for node in nodes
        }
        for u in nodes:
            w_sum = out_weights[u]
            if w_sum <= 0.0:
                continue
            share = damping * scores[u] / w_sum
            for v, weight in edges[u].items():
                new_scores[v] += share * weight
        scores = new_scores

    return scores


class RepoMapBuilder:
    """Builds a token-budgeted AST + PageRank Repo Map for a Python repository."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def scan_files(self) -> list[FileIndex]:
        """Recursively index all Python files under the repository root."""
        indices: list[FileIndex] = []
        for path in sorted(self.root.rglob("*.py")):
            if any(part in _SKIP_DIRS for part in path.relative_to(self.root).parts):
                continue
            rel = path.relative_to(self.root).as_posix()
            indexed = index_python_file(path, rel)
            if indexed is not None:
                indices.append(indexed)
        return indices

    def rank_files(
        self,
        indices: list[FileIndex],
        focus_query: str = "",
        focus_symbols: list[str] | None = None,
    ) -> list[tuple[FileIndex, float]]:
        """Rank files by cross-file AST reference PageRank with optional query personalization."""
        if not indices:
            return []

        by_path = {fi.rel_path: fi for fi in indices}
        symbol_to_files: dict[str, set[str]] = defaultdict(set)
        for fi in indices:
            for sym in fi.symbols:
                symbol_to_files[sym.name].add(fi.rel_path)

        # Build directed edges: file A references symbol defined in file B -> edge A -> B
        edges: dict[str, dict[str, float]] = {fi.rel_path: defaultdict(float) for fi in indices}
        for fi in indices:
            for ref in fi.references:
                for target in symbol_to_files.get(ref, ()):
                    if target != fi.rel_path:
                        edges[fi.rel_path][target] += 1.0

        # Personalization vector boosted by task-mentioned symbols / filenames
        tokens = set(_IDENT_RE.findall(focus_query))
        if focus_symbols:
            tokens.update(focus_symbols)
        tokens_lower = {t.lower() for t in tokens}

        personalization: dict[str, float] = {}
        for fi in indices:
            weight = 1.0
            rel_lower = fi.rel_path.lower()
            stem_lower = Path(fi.rel_path).stem.lower()
            if stem_lower in tokens_lower or any(
                t in rel_lower for t in tokens_lower if len(t) >= 4
            ):
                weight += 4.0
            for sym in fi.symbols:
                if sym.name in tokens or sym.name.lower() in tokens_lower:
                    weight += 3.0
            # Mildly down-weight test files unless explicitly queried
            if (
                rel_lower.startswith("tests/") or "/tests/" in rel_lower
            ) and "test" not in tokens_lower:
                weight *= 0.4
            personalization[fi.rel_path] = weight

        scores = _compute_pagerank(
            nodes=[fi.rel_path for fi in indices],
            edges=edges,
            personalization=personalization,
        )
        ranked = [(by_path[path], score) for path, score in scores.items()]
        ranked.sort(key=lambda item: (-item[1], item[0].rel_path))
        return ranked

    def render(
        self,
        focus_query: str = "",
        focus_symbols: list[str] | None = None,
        max_files: int = 20,
        max_chars: int = 6000,
    ) -> str:
        """Render a compact, character-budgeted Repo Map string."""
        indices = self.scan_files()
        if not indices:
            return "(empty repository: no Python files found)"

        ranked = self.rank_files(indices, focus_query=focus_query, focus_symbols=focus_symbols)
        lines: list[str] = [
            f"Repository Map ({len(indices)} Python files, ranked by AST PageRank):"
        ]
        used = len(lines[0])

        for fi, _score in ranked[:max_files]:
            block_lines = [f"\n{fi.rel_path} ({fi.line_count} lines):"]
            for sym in fi.symbols[:25]:
                doc_suffix = f"  # {sym.doc}" if sym.doc else ""
                block_lines.append(f"  L{sym.lineno}: {sym.signature}{doc_suffix}")
            if not fi.symbols:
                block_lines.append("  (module-level script / no top-level defs)")
            block = "\n".join(block_lines)
            if used + len(block) > max_chars:
                lines.append("\n... (repo map truncated to budget)")
                break
            lines.append(block)
            used += len(block)

        return "\n".join(lines)
