# mini-coding-agent

Lightweight, test-driven Python Coding Agent with **AST PageRank Repo Map**, **isolated temporary workspace & AST syntax gate**, **snapshot rollback**, **KV-cache-aware episodic context compaction**, and **SFT/RLVR trajectory export**.

Designed as a transparent, single-source engineering & ablation harness (~1,600 lines of strict-typed Python) — every evaluation script under `eval/` directly imports and executes `src/coding_agent/`.

---

## Architecture

```mermaid
flowchart TD
    User["CLI / Eval Caller"] --> Agent["CodingAgent (agent.py)"]
    Agent --> RM["RepoMapBuilder (repo_map.py)<br/>AST Symbols + PageRank"]
    RM --> Prefix["Static Prompt Prefix<br/>(System + Tools + Repo Map)"]
    Agent --> Ctx["ContextManager (context.py)<br/>full | episodic_compaction | observation_masking | llm_summary"]
    Prefix --> Ctx
    Ctx --> LLM["OpenAICompatibleLLM (llm.py)<br/>Tokens + Prefix Cache Telemetry"]
    LLM -->|"tool_calls"| Tools["ToolRegistry (tools.py)<br/>Pydantic Schema + AST Syntax Gate"]
    Tools --> SB["WorkspaceSandbox (sandbox.py)<br/>Temp Copy + Path Guard + Snapshot Stack + Env-Sanitized Pytest"]
    SB -->|"role='tool' observation"| Agent
    Agent --> Tracer["RunTrace (tracer.py)<br/>JSONL Trace + SFT loss_mask Export"]
```

### Core Modules (`src/coding_agent/`)
- **`repo_map.py`**: Parses `.py` files via Python `ast` to extract classes, methods, functions, signatures, first-line docstrings, and cross-file references; runs iterative **PageRank** (with task-query personalization) to render a token-budgeted Repo Map.
- **`sandbox.py`**: Copies the target repo into an isolated temporary workspace (never mutates the source repo), enforces strict path containment (`resolve().relative_to`), provides an undo-stack snapshot & `rollback` mechanism, exports clean `unified diff`, enforces hard subprocess timeouts, strips sensitive environment variables (`*_API_KEY`, `*_TOKEN`, `*_SECRET`, etc.) from test subprocesses, and trims large test logs while preserving head/tail + `FAILED` / `Traceback` blocks. *(Note: this is local temporary-workspace isolation rather than OS/container sandboxing.)*
- **`tools.py`**: 6 fine-grained Pydantic-validated tools (`get_repo_map`, `read_file`, `search_code`, `edit_file`, `run_tests`, `rollback`). `edit_file` enforces unique block matching and runs `ast.parse()` **before** snapshotting or writing, automatically rejecting syntax-breaking edits.
- **`context.py`**: Separates a cache-stable static prefix from dynamic history, supporting four switchable policies: `full` (default), `episodic_compaction` (append-only until a prompt-token threshold is crossed, then folds older turns into a single working-memory checkpoint to preserve KV prefix caching), `observation_masking`, and `llm_summary`.
- **`agent.py`**: Native OpenAI tool-calling loop with 4 reliability guards: `max_steps`, `max_total_tokens`, repeated-call loop detection/recovery, and a test-verification completion gate.
- **`tracer.py`**: Saves structured JSONL step traces (including `prompt_cache_hit_tokens`, `prompt_cache_miss_tokens`, `summary_tokens`, `grand_total_tokens`, and `compaction_count`) and exports SFT/RLVR trajectories with explicit `loss_mask` (`assistant=1`, `tool/system/user=0`) via `coding-agent solve --sft-out`.

---

## Quick Start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env
# Fill in DEEPSEEK_API_KEY (or OPENAI_API_KEY) in .env
```

### Run the CLI on Any Local Python Repository

```bash
coding-agent solve \
  --repo /path/to/your/python-repo \
  --task "Fix coupon stacking order in commerce/pricing.py" \
  --test-cmd "pytest -q" \
  --context-policy full \
  --trace-out traces/run.jsonl \
  --sft-out traces/sft.json \
  --patch-out traces/fix.diff

coding-agent inspect-trace traces/run.jsonl
```

### Run Quality Gates Locally

```bash
pytest -v
ruff check src tests eval
ruff format --check src tests
mypy src tests
```

---

## Empirical Ablation Results (DeepSeek-Chat, `temperature=0.0`)

All evaluations below were executed directly against the real `deepseek-chat` API via single-source `eval/` scripts importing `coding_agent` on the same codebase version. Both gains **and** negative trade-offs are reported honestly.

### 1. Multi-File Python Repo Bug-Fix Suite (9-file package, 12 tasks: 8 single-module + 4 coupled multi-file)

Command (`max_steps=15`, `keep_recent=2`, `compaction_threshold=5500`):
```bash
python eval/run_repo_ablation.py
```

| Ablation Arm | Resolve Rate | Avg Steps | Avg Prompt Tokens | Prefix Cache Hit Rate | Avg Uncached Prompt Tokens (Real Cost) | Avg Compactions | Avg Total Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| `no_repo_map_full` | 9/12 (75.0%) | 11.92 | 69,368.2 | 91.6% | 5,794.8 | 0.00 | 71,034.3 |
| **`repo_map_full`** | **12/12 (100.0%)** | **9.58** | 49,681.2 | **89.4%** | **5,265.2** | 0.00 | 50,924.2 |
| `repo_map_obs_masking` (`K=2`) | 3/12 (25.0%) | 14.83 | 54,201.9 | 71.5% | 15,439.4 | 0.00 | 55,594.5 |
| `repo_map_llm_summary` (`K=2`) | 5/12 (41.7%) | 13.17 | 45,928.9 | 56.0% | 20,222.2 | 0.00 | 57,115.1 |
| **`repo_map_episodic`** (`T=5500, K=2`) | **11/12 (91.7%)** | 11.33 | 46,511.7 | **82.7%** | 8,026.3 | 1.58 | **48,908.1** |

**Key Findings & Trade-Offs:**
1. **AST PageRank Repo Map (`no_repo_map_full` → `repo_map_full`)**: Raised resolve rate from **75.0% → 100.0% (+25.0 pp, including 4/4 vs. 2/4 on coupled multi-file bugs)**, reduced average steps by **19.6% (11.92 → 9.58)**, cut total tokens by **28.3% (71,034.3 → 50,924.2)**, and lowered uncached prompt cost by **9.1% (5,794.8 → 5,265.2)**.
2. **Per-Step Compression Busts KV Prefix Cache**: Mutating earlier history every turn (`observation_masking` and `llm_summary`, `K=2`) collapsed prefix cache hit rate from **89.4% → 71.5% / 56.0%**, **3x–4x'd uncached prompt tokens** (`5,265.2 → 15,439.4 / 20,222.2`), and dropped resolve rate to **25.0% / 41.7%** due to lost file context causing exact `search_block` misses.
3. **Episodic Threshold Compaction (`repo_map_episodic`) Closes Most of the Gap**: Staying strictly append-only until prompt tokens cross `5,500` (triggering an average of `1.58` checkpoints/run) recovered resolve rate from **25.0%–41.7% → 91.7% (11/12)**, restored prefix cache hit rate to **82.7%**, cut uncached prompt tokens by **48%–60%** relative to per-step compression, and achieved the lowest raw total tokens (`48,908.1`). **Trade-off**: on short ~10-step runs that already fit comfortably in context, `full` still beats `episodic_compaction` (+8.3 pp resolve rate, -2,761 uncached tokens); therefore `full` is the default, and `episodic_compaction` is reserved for long-horizon runs approaching context limits.

### 2. Official BigCodeBench-Hard (`v0.1.2`, Instruct, 28 OS-verified stdlib tasks, Zero Test Leakage)

Command (`use_repo_map=False`, `context_policy="full"`, `max_steps=10`):
```bash
python eval/run_bigcodebench_eval.py
```

*(Out of 34 stdlib-only tasks in `bigcode/bigcodebench-hard v0.1.2`, 28 pass official `canonical_solution` natively on Windows Python 3.13; the remaining 6 rely on Linux-only shell utilities and are excluded deterministically via preflight check. Held-out official tests are never exposed to the agent.)*

| Arm | Official Held-Out `Pass@1` | Agent Self-Test Pass Rate | Prefix Cache Hit Rate | Avg Steps | Avg Total Tokens | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|
| `Zero-Shot` (`deepseek-chat`) | **10/28 (35.7%)** | N/A | N/A | 1.00 | 460.1 | 1.14s |
| `CodingAgent` (Self-Written TDD, `full`) | 8/28 (28.6%) | 25/28 (89.3%) | **91.0%** | 7.86 | 26,807.5 | 13.28s |

**Key Finding (Self-Test Confirmation Bias):**
Even with append-only `full` context (achieving **91.0%** prefix cache hit rate), without an external ground-truth test oracle the agent passed **89.3% (25/28)** of its own generated tests while held-out `Pass@1` trailed Zero-Shot (**28.6% vs. 35.7%**) due to specification drift (overfitting edge-case assumptions to self-authored assertions). Contrast this with Benchmark 1 (**100.0%** resolve rate): TDD self-repair delivers large gains when anchored to an authoritative external test oracle, but self-authored tests alone remain vulnerable to confirmation bias.

---

## License

MIT
