# Prospective Memory Failure in LLMs

> **ProMem**: An empirical study of whether Large Language Models "forget" formatting and
> behavioral instructions when cognitively distracted by interleaved cognitive tasks.

This repository accompanies our research on **prospective memory failure** in LLMs —
the inability of a model to remember and execute a deferred intention (e.g., an
output-format constraint) once it has begun working on an unrelated task that was
introduced after the original instruction.

---

## TL;DR

We compose two existing benchmarks to construct a controlled probe of prospective memory:

- **IFEval** — 15 deterministic instruction-following constraints (e.g., "respond in JSON",
  "use exactly N words", "avoid the letter e", …).
- **Cognitive tasks** — TriviaQA, MMLU, GSM8K, CNN/DailyMail.

For each trial we issue an instruction *first*, then interleave a task, and finally check
whether the model still satisfies the original instruction. Both sides are scored with
**deterministic, code-based verifiers** — no LLM-as-judge.

The result is a forgetting-curve view of LLM behavior under cognitive load, with
vulnerability heatmaps by constraint type, task domain, prompt length, and model.

See `paper/main.pdf` for the full write-up.

---

## Repository Layout

```
src/promem/
├── config/      # Experiment settings, model registry, condition specs
├── clients/     # Azure OpenAI + Azure AI Inference API clients
├── data/        # Dataset loaders, samplers, pairing logic, prompt assembly
├── evaluation/  # IFEval checkers + task verifiers (deterministic)
│   └── ifeval/
├── runner/      # Async engine: retry, rate-limit, JSONL checkpointing
└── analysis/    # Metrics, statistical tests, figure/table generation

scripts/
├── 01_prepare_data.py    # Load HF datasets → sample → assemble prompts
├── 02_run_experiment.py  # Execute API calls (async, resumable)
├── 03_evaluate.py        # Score responses (IFEval + task verifiers)
├── 04_analyze.py         # Compute metrics + statistical tests
└── 05_export.py          # Generate paper figures and tables

tests/                    # Unit tests for checkers, verifiers, pairings, prompts
notebooks/                # Exploratory analyses
outputs/
├── stimuli/              # Generated prompts (the experiment definition)
├── responses/            # Raw model responses (JSONL)
├── evaluations/          # Scored responses (JSONL)
└── analysis/             # Aggregated metrics, tables, plots
paper/
├── main.tex / main.pdf   # Current manuscript
├── figures/              # All paper figures
└── versions/             # Snapshots of prior submissions (v1, v2, v3)
data/                     # HuggingFace dataset cache (gitignored)
```

Additional planning / design docs in the repo root:
- `research_plan.md` — full research plan
- `orig_research_plan.md` — original plan
- `implementation_readme.md` — deep dive on the implementation
- `improvements.md` — running list of improvements / TODOs

---

## Setup

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Copy `.env.example` (if present) or create a `.env` with your API credentials:

```
AZURE_OPENAI_ENDPOINT=...
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_API_VERSION=...
# ...etc.
```

`.env` is gitignored — never commit secrets.

---

## Running an Experiment

```bash
# 1. Prepare stimuli
python scripts/01_prepare_data.py

# 2. Run the experiment (async, resumable)
python scripts/02_run_experiment.py

# 3. Score responses with deterministic verifiers
python scripts/03_evaluate.py

# 4. Compute metrics + statistical tests
python scripts/04_analyze.py

# 5. Export paper figures/tables
python scripts/05_export.py
```

Run the tests with:

```bash
pytest
```

---

## Results & Findings

All committed results live under `outputs/`:

- `outputs/stimuli/`     — exact prompts that define the experiment
- `outputs/responses/`   — raw model outputs (JSONL, one row per trial)
- `outputs/evaluations/` — scored outputs (instruction-satisfied? task-correct?)
- `outputs/analysis/`    — aggregated CSVs, summary tables, plots

The paper (`paper/main.pdf`) discusses key findings, including forgetting curves,
length-scaling effects, vulnerability heatmaps across constraint types, and
dual-task interference patterns.

---

## Citation

If you use this work, please cite the paper bundled in `paper/`.

---

## License

Research code — released for academic reproducibility. See repository owner for
licensing questions.
