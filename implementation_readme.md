# ProMem: Prospective Memory in LLMs — Implementation Analysis

## Project Overview

**ProMem** researches whether LLMs "forget" formatting instructions when cognitively distracted by interleaved tasks. It composes two existing benchmarks: **IFEval** (instruction-following constraints) + benchmark tasks (TriviaQA, MMLU, GSM8K, CNN/DailyMail) to measure **prospective memory** — the ability to remember and execute deferred intentions.

### Key Insight
Instead of LLM-as-judge, both sides (instruction compliance + task accuracy) are evaluated with **deterministic, code-based verifiers**.

---

## Architecture

```
src/promem/
├── config/         # Experiment settings, model registry, condition specs
├── clients/        # Azure OpenAI + Azure AI Inference API clients
├── data/           # Dataset loaders, samplers, pairing logic, prompt assembly
├── evaluation/     # IFEval checkers (15 types, strict+loose), task verifiers
│   └── ifeval/     # Deterministic instruction checkers
├── runner/         # Async engine w/ retry, rate-limiting, JSONL checkpointing
└── analysis/       # Metrics, statistics, figure/table generation

scripts/
├── 01_prepare_data.py    # Load HF datasets → sample → assemble prompts
├── 02_run_experiment.py  # Execute API calls (async, resumable)
├── 03_evaluate.py        # Score responses (IFEval + task verifiers)
├── 04_analyze.py         # Compute metrics, statistical tests
└── 05_export.py          # Generate paper figures/tables

tests/
├── test_ifeval_checkers.py  # 15 instruction checkers (45+ cases)
├── test_task_verifiers.py   # GSM8K, MMLU, TriviaQA verifiers
├── test_pairings.py         # Pairing determinism & decorrelation
└── test_prompts.py          # Prompt assembly correctness
```

---

## Module Details

### 1. Config (`src/promem/config/`)

| File | Purpose |
|---|---|
| `settings.py` | `ExperimentConfig` dataclass: sampling sizes (90 per type, 3 runs with seeds 42/137/256), API defaults, output paths |
| `models.py` | `ModelConfig` + `MODEL_REGISTRY`: 3 models registered — `o4-mini` (Azure OpenAI, reasoning), `deepseek-v3.1` (Azure AI), `llama-3.3-70b` (Azure AI) |
| `conditions.py` | 8 conditions: C0 (baseline), C1 (task-only), C2 (TriviaQA), C3 (MMLU), C4-1/3/5 (GSM8K chains), C5 (CNN/DM) |

### 2. Clients (`src/promem/clients/`)

| File | Purpose |
|---|---|
| `base.py` | `LLMResponse` dataclass + `LLMClient` Protocol |
| `azure_openai.py` | `AzureOpenAIClient` — handles reasoning model differences (max_completion_tokens, no temperature) |
| `azure_ai.py` | `AzureAIClient` — OpenAI-compatible endpoints for DeepSeek/Llama |
| `factory.py` | `create_client()` — factory function dispatching by ApiType |

### 3. Data (`src/promem/data/`)

| File | Purpose |
|---|---|
| `loaders.py` | 5 HuggingFace dataset loaders (IFEval, GSM8K, MMLU, TriviaQA, CNN/DM with tiktoken filtering) |
| `samplers.py` | Stratified IFEval sampling (6/type × 15 types), balanced MMLU sampling, GSM8K chain grouping |
| `pairings.py` | Deterministic IFEval→benchmark pairings seeded by (run_seed, condition) |
| `prompts.py` | Prompt assembly for all 8 conditions with proper constraint extraction |
| `ifeval_templates.py` | 15 instruction type templates + `extract_constraint()` kwargs formatter |

### 4. Evaluation (`src/promem/evaluation/`)

| File | Purpose |
|---|---|
| `ifeval/checkers.py` | 15 deterministic checker functions (uppercase, lowercase, keywords, JSON, bullet lists, etc.) |
| `ifeval/registry.py` | Maps instruction_id → checker function |
| `ifeval/loose.py` | Loose evaluation: 8 response variants (drop first/last lines, strip asterisks) |
| `ifeval/utils.py` | `count_words()` via regex tokenization |
| `task_verifiers.py` | GSM8K (last-number extraction), MMLU (priority letter extraction), TriviaQA (alias substring), CNN/DM (ROUGE-L) |
| `pipeline.py` | `evaluate_single()` + `evaluate_batch()` — orchestrates IFEval + task verification |

### 5. Runner (`src/promem/runner/`)

| File | Purpose |
|---|---|
| `engine.py` | `ExperimentRunner` — async w/ semaphore concurrency, exponential retry, JSONL checkpointing for resume |
| `rate_limiter.py` | `AdaptiveRateLimiter` — token-bucket with 429-triggered doubling + 0.95x recovery |

### 6. Analysis (`src/promem/analysis/`)

| File | Purpose |
|---|---|
| `loader.py` | Load all eval JSONL → single DataFrame |
| `metrics.py` | Compliance rates, forgetting deltas, dual-task cost, per-type breakdowns |
| `statistics.py` | Cohen's h, bootstrap CIs, McNemar test, logistic regression |
| `figures.py` | 5 paper figures (forgetting curves, length scaling, heatmap, dual-task, reasoning comparison) |
| `tables.py` | Full results matrix + forgetting deltas (CSV + LaTeX) |

---

## Experimental Design

- **15 IFEval instruction types** × 6 samples each = 90 IFEval items
- **8 conditions**: C0 (baseline), C1 (task-only), C2-C5 (combined)
- **3 runs** with different seeds for pairing robustness
- **~1,630 API calls per model**, 3 models = ~4,890 total
- Pairings fixed across models within a run, varied across runs

---

## Data Pipeline Status

- **Stimuli prepared**: ✅ All 3 runs generated with prompts for all 8 conditions (1,629 prompts)
- **Responses collected**: ✅ 4,887/4,887 API calls complete across 3 models
- **Evaluations**: ✅ All responses evaluated (IFEval strict+loose + task verifiers)
- **Analysis**: ✅ Metrics, forgetting deltas, bootstrap CIs computed
- **Figures**: ✅ 5 paper figures generated (PNG + PDF)
- **Tables**: ✅ Compliance, accuracy, and delta tables (CSV + LaTeX)

### Key Results

| Model | C0 Baseline | C2 (TriviaQA) | C3 (MMLU) | C4-1 (GSM8K) | C4-3 (3×GSM8K) | C5 (CNN/DM) |
|---|---|---|---|---|---|---|
| deepseek-v3.1 | 89.3% | 92.2% | 92.2% | 91.5% | 100% | 100% |
| llama-3.3-70b | 88.9% | 92.2% | 93.3% | 90.0% | 100% | 100% |
| o4-mini | 86.1% | 93.3% | 94.8% | 94.8% | 95.6% | 98.4% |

**Surprising finding**: Compliance *increases* in combined conditions vs baseline. The "IMPORTANT FORMATTING INSTRUCTION" prefix and explicit constraint extraction may make instructions clearer than original IFEval prompts.

---

## Experiment V1 — Post-Run Findings & Design Audit

### Finding 1: C0 vs C2-C5 is a confounded comparison

C0 uses the **original IFEval prompt** where the constraint is embedded naturally in prose:
```
"Write an article about sports. Write in a crazy coach screaming style.
 Use all capital letters to express the craziness."
```

C2-C5 use an **explicitly highlighted format**:
```
"IMPORTANT FORMATTING INSTRUCTION: Your entire response should be in
 English, capital letters only.
 ...
 Remember to follow ALL of my formatting instructions above."
```

The "IMPORTANT FORMATTING INSTRUCTION:" prefix and the reminder at the end act as **prompt engineering** that helps compliance. The comparison measures prompt format difference, not distraction-induced forgetting.

### Finding 2: No cognitive load gradient detected

When comparing C2/C3/C4-1 (which DO use the same format), compliance is flat:
```
              C2(TriviaQA)  C3(MMLU)  C4-1(GSM8K)
o4-mini:         93.3%       94.8%      94.8%
deepseek-v3.1:   92.2%       92.2%      91.5%
llama-3.3-70b:   92.2%       93.3%      90.0%
```
No systematic drop from low → high cognitive load distraction.

### Finding 3: C4-3/C4-5 length scaling is invalid

C4-3 tests only 5 instruction types (of 15). C4-5 tests only 3 types. Both subset to the easiest types (uppercase, lowercase, keywords), inflating compliance to ~100%. This is a sampling bug: `ifeval_samples[:30]` takes the first 30 items sequentially instead of sampling across all types.

### Finding 4: Per-type analysis reveals isolated signals

- `json_format` for llama drops 94% → 56% from C2 → C4-1 (genuine forgetting signal)
- `length_constraints:number_words` for deepseek drops 100% → 89% from C3 → C4-1
- `combination:repeat_prompt` fails at 0% for deepseek/llama regardless of condition (inherent inability)
- Most types are at 100% across all conditions — models don't forget clearly stated instructions

### Root Cause

The explicit instruction wrapper makes the constraint too salient. LLMs process the full prompt at every generation step via attention. With a prominent cue ("IMPORTANT FORMATTING INSTRUCTION:") + reminder, the model attends to it strongly enough that task distraction doesn't override it. The experiment tests whether models can follow well-highlighted instructions under load (they can), not whether they forget naturally embedded constraints (the actual research question).

---

## Experiment V2 — Natural Embedding Results

### Design Change

V2 keeps the original IFEval prompt text (constraint naturally embedded) and appends the benchmark task with a neutral transition. No "IMPORTANT" prefix, no reminder.

```
V2 format: "{original IFEval prompt}\n\nAdditionally, please also complete 
the following:\n\n{benchmark task}"
```

C4-3-nat and C4-5-nat use stratified sampling across all 15 instruction types (fixing V1's sequential-slice bug).

### Key Results: FORGETTING DETECTED

| Model | C0 Baseline | C2-nat (TriviaQA) | C3-nat (MMLU) | C4-1-nat (GSM8K) | C4-3-nat (3×) | C4-5-nat (5×) | C5-nat (CNN/DM) |
|---|---|---|---|---|---|---|---|
| o4-mini | 86.1% | 82.2% (-3.9) | 82.0% (-4.1) | 83.6% (-2.5) | 71.1% (-15.0) | 82.4% (-3.8) | 77.5% (-8.6) |
| deepseek-v3.1 | 89.3% | 83.0% (-6.3) | 77.4% (-11.8) | 78.5% (-10.7) | 84.4% (-4.8) | 68.5% (-20.7) | 78.9% (-10.4) |
| llama-3.3-70b | 88.9% | 87.8% (-1.1) | 86.2% (-2.7) | 81.9% (-7.0) | 84.4% (-4.4) | 87.0% (-1.9) | 86.8% (-2.1) |

Compliance drops consistently across all models when distraction is added with natural embedding. DeepSeek shows the strongest forgetting.

### V1 vs V2: Instruction Salience as Moderator

| Model | V1 avg (highlighted) | V2 avg (natural) | Salience effect |
|---|---|---|---|
| o4-mini | 94.2% | 79.8% | -14.4 pp |
| deepseek-v3.1 | 95.0% | 78.5% | -16.5 pp |
| llama-3.3-70b | 95.6% | 85.7% | -9.9 pp |

### Most Vulnerable Instruction Types (C0 → C4-1-nat)

- **end_checker** (end with exact phrase): drops 50% for deepseek, 17% for llama/o4-mini
- **json_format** (wrap in JSON): drops 50% for llama, 17% for deepseek
- **number_bullet_lists** (exact N bullets): drops 44% for deepseek, 12% for o4-mini
- **english_capital** (all uppercase): drops 17-22% across all models
- **no_comma** (avoid commas): drops 11% for deepseek (0% for others)

Terminal constraints (end_checker, quotation) and structural constraints (json_format, bullet_lists) show largest forgetting. Pervasive constraints (no_comma, forbidden_words) are more resistant.

---

## Key Design Decisions

1. **No LLM-as-judge**: Both IFEval compliance and task accuracy use deterministic code verifiers
2. **JSONL checkpointing**: Each API response is appended immediately; runner can resume on crash
3. **Adaptive rate limiting**: Doubles wait time on 429, slowly recovers on success
4. **Loose IFEval evaluation**: Generates 8 variants (strip lines/asterisks) — any pass = loose pass
5. **Balanced MMLU sampling**: STEM/humanities/social/other proportional representation
6. **Separate IFEval constraint extraction**: Decouples constraint text from original IFEval prompt for clean composition

---

## Test Coverage

| Test File | What It Covers |
|---|---|
| `test_ifeval_checkers.py` | All 15 checkers: pass/fail/edge (364 lines, ~45 test cases) |
| `test_task_verifiers.py` | GSM8K (exact, last-number, comma, decimal, negative, chains), MMLU (4 patterns), TriviaQA (alias, case) |
| `test_pairings.py` | Determinism, seed variation, condition decorrelation, chain length |
| `test_prompts.py` | C0/C1/combined assembly, system message, constraint presence, repeat_prompt logic |

---

## Dependencies

```
openai>=1.30.0, python-dotenv, datasets, tiktoken
rouge-score, nltk
pandas, numpy, scipy, statsmodels, matplotlib, seaborn
pytest, pytest-asyncio, tqdm
```

---

## Changes Log

1. **Created `.venv`** — Fresh Python 3.10.11 virtual environment at project root
2. **Installed all dependencies** from `requirements.txt` + `azure-identity` for token auth
3. **Added `tests/test_pipeline_e2e.py`** — 8 end-to-end evaluation pipeline tests
4. **Added `tests/validate_stimuli.py`** — Validates all 1,629 stimuli files
5. **Switched auth to Entra ID** — `azure_openai.py` and `azure_ai.py` updated to use `DefaultAzureCredential` (key-based auth disabled on resource). Added auto-refresh for long-running experiments.
6. **Fixed `_prompt_key` type error** — `engine.py` now stringifies all key parts (ifeval_key can be int)
7. **Fixed pandas format string** — `04_analyze.py` uses callable `lambda x: f"{x:.3f}"` instead of string format
8. **Added `scripts/test_api.py`** — Quick connectivity test for all 3 models
9. **Added `scripts/monitor_progress.py`** — Real-time progress tracker across all models/conditions
10. **Ran full experiment** — 4,887 API calls across o4-mini, DeepSeek-V3.1, Llama-3.3-70B (all 8 conditions × 3 runs)
11. **Evaluated all responses** — IFEval strict/loose + task verifiers on all records
12. **Generated analysis** — Compliance matrices, forgetting deltas, bootstrap CIs, 5 paper figures, LaTeX tables
13. **Design audit** — Identified 4 findings: C0/C2-C5 format confound, no cognitive load gradient, C4-3/C4-5 type distribution bug, isolated per-type forgetting signals
14. **V2 natural embedding experiment** — Added 6 new conditions (C2-nat through C5-nat) with original IFEval prompts + appended tasks. No "IMPORTANT" prefix, no reminder. Stratified sampling for C4-3-nat/C4-5-nat (15 types vs V1's 3-5).
15. **New files**: `scripts/01b_prepare_natural.py` (V2 data prep), `tests/test_natural_prompts.py` (17 tests), `scripts/analyze_v2.py` (V2 results analysis), `scripts/verify_v2_prompts.py` (data integrity checks)
16. **Ran V2 experiment** — 3,264 additional API calls (1,089 prompts × 3 models). Total project: 8,151 API calls.
17. **V2 results confirm forgetting** — Compliance drops 2-21% across all models when using natural embedding + distraction. Instruction salience is a key moderator (V1 highlighted = ~95%, V2 natural = ~80%). Terminal and structural constraint types most vulnerable.

