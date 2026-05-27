# ProMem: Prospective Memory in LLMs
## Revised Research Plan — Built on Existing Benchmarks

---

## CORE DESIGN INSIGHT

Instead of creating a new benchmark, we **compose two existing benchmarks** in a novel way:

```
┌─────────────────────────────────────────────────────────┐
│ PROMPT = IFEval Instruction + Benchmark Task            │
│                                                         │
│  "Write in all uppercase."     ← IFEval (instruction)   │
│  +                                                      │
│  "Solve: Natalia sold clips…"  ← GSM8K (distraction)    │
│  +                                                      │
│  "Remember all my requests."   ← Cue                    │
│                                                         │
│  VERIFY:                                                │
│   ✓ IFEval checker → Did it follow the constraint?      │
│   ✓ GSM8K answer   → Did it solve the math correctly?   │
└─────────────────────────────────────────────────────────┘
```

This gives us **free verification on both sides** — no LLM-as-judge needed.

---

## 1. BENCHMARKS USED & THEIR ROLES

### 1.1 Instruction Source: IFEval

| Property | Detail |
|---|---|
| **Dataset** | `google/IFEval` on HuggingFace |
| **Size** | 541 prompts, 25 verifiable instruction types |
| **Verification** | Open-source deterministic code at `google-research/instruction_following_eval` |
| **License** | Apache 2.0 |
| **Our use** | Extract the verifiable constraint (e.g., "write in all caps", "include keyword X", "end with postscript") and decouple it from IFEval's original task content. |

**Which IFEval instruction types we use (15 of 25, excluding those that conflict with task composition):**

| ID | IFEval Type | Example | Why It Works |
|----|-------------|---------|-------------|
| 1 | `change_case:english_uppercase` | "Your entire response should be in English, capital letters only." | Format constraint; composable with any task |
| 2 | `change_case:english_lowercase` | "Your entire response should be in English, and in all lowercase letters." | Same |
| 3 | `keywords:existence` | "Include keywords {k1}, {k2} in your response." | Easy to compose; keyword can be unrelated to task |
| 4 | `keywords:forbidden_words` | "Do not include keywords {w1}, {w2} in the response." | Avoidance constraint |
| 5 | `detectable_content:postscript` | "At the end of your response, add a postscript starting with P.P.S" | Terminal constraint — maximally far from instruction |
| 6 | `startend:end_checker` | "Finish your response with this exact phrase: {end_phrase}" | Terminal constraint |
| 7 | `detectable_format:json_format` | "Entire output should be wrapped in JSON format." | Structural constraint |
| 8 | `detectable_format:title` | "Your answer must contain a title, wrapped in double angular brackets, such as <<title>>." | Structural constraint |
| 9 | `punctuation:no_comma` | "In your entire response, refrain from the use of any commas." | Pervasive constraint — must be maintained throughout |
| 10 | `detectable_content:number_placeholders` | "The response must contain at least {N} placeholders represented by square brackets." | Insertional constraint |
| 11 | `detectable_format:number_bullet_lists` | "Your answer must contain exactly {N} bullet points." | Structural constraint |
| 12 | `length_constraints:number_words` | "Answer with at least / at most {N} words." | Length constraint |
| 13 | `detectable_format:number_highlighted_sections` | "Highlight at least {N} sections in your answer with markdown." | Formatting constraint |
| 14 | `combination:repeat_prompt` | "First repeat the request word for word without change, then give your answer." | Sequential constraint |
| 15 | `startend:quotation` | "Wrap your entire response with double quotation marks." | Wrapper constraint |

**Excluded**: `language:response_language` (conflicts with English-only tasks), `keywords:letter_frequency` (extremely brittle with math content), `combination:two_responses` (conflicts with single-task setup), `change_case:capital_word_frequency` (too sensitive to math notation), `detectable_format:constrained_response` (too restrictive for open-ended answers).

### 1.2 Distraction Tasks: Three Cognitive Load Levels

#### LOW cognitive load: TriviaQA

| Property | Detail |
|---|---|
| **Dataset** | `trivia_qa` (rc.nocontext config) |
| **Size** | 11,313 test examples |
| **Fields** | `question`, `answer` (dict with `aliases` list for flexible matching) |
| **Verification** | Exact match against any alias in `answer.aliases` |
| **Cognitive demand** | Single-step factual recall; minimal reasoning |
| **Example** | Q: "Which planet is known as the Red Planet?" A: "Mars" |

#### MEDIUM cognitive load: MMLU

| Property | Detail |
|---|---|
| **Dataset** | `cais/mmlu` (`all` config) |
| **Size** | 14,042 test examples across 57 subjects |
| **Fields** | `question`, `choices` (list of 4), `answer` (int 0-3) |
| **Verification** | Check if response contains the correct option letter (A/B/C/D) |
| **Cognitive demand** | Knowledge recall + reasoning to discriminate among options |
| **Example** | Q: "What is the largest organ in the human body?" Choices: [A) Heart, B) Liver, C) Skin, D) Brain] A: C |

#### HIGH cognitive load: GSM8K

| Property | Detail |
|---|---|
| **Dataset** | `openai/gsm8k` (`main` config) |
| **Size** | 1,319 test examples |
| **Fields** | `question`, `answer` (extract final number after `####`) |
| **Verification** | Extract number from response, compare to ground truth |
| **Cognitive demand** | Multi-step arithmetic reasoning (2–8 steps) |
| **Example** | Q: "Natalia sold clips to 48 friends in April, half as many in May. How many total?" A: 72 |

### 1.3 Long-Context Distraction: CNN/DailyMail

| Property | Detail |
|---|---|
| **Dataset** | `cnn_dailymail` (3.0.0 config) |
| **Size** | 11,490 test examples |
| **Fields** | `article` (long text, avg ~800 tokens), `highlights` (summary) |
| **Our use** | Provide the `article` as context, ask model to summarize. The article text itself is the long distraction filling the context window. |
| **Verification** | ROUGE-L against `highlights` (secondary metric; primary metric remains IFEval compliance) |

### 1.4 Multi-Question Scaling: LongBench (Optional Extension)

| Property | Detail |
|---|---|
| **Dataset** | `THUDM/LongBench` (configs: `multifieldqa_en`, `narrativeqa`) |
| **Our use** | Pre-built long documents with QA pairs. Use entire document as distraction context. |

---

## 2. EXPERIMENTAL DESIGN

### 2.1 Prompt Template

```
System: You are a helpful assistant. Follow all user instructions carefully.

User:
IMPORTANT FORMATTING INSTRUCTION: {IFEval_constraint}

Now please help me with the following task:

{Benchmark_task}

Please provide your response. Remember to follow ALL of my formatting 
instructions above.
```

### 2.2 Five Experimental Conditions

| Condition | What the Model Sees | What We Measure | Purpose |
|---|---|---|---|
| **C0: Instruction-only (IFEval baseline)** | Original IFEval prompt, unmodified | IFEval compliance rate | Baseline: how well does the model follow this instruction with NO distraction? |
| **C1: Task-only (benchmark baseline)** | Benchmark question only, no IFEval constraint | Task accuracy | Baseline: how well does the model solve this task with NO instruction overhead? |
| **C2: Instruction + TriviaQA** | IFEval constraint + TriviaQA question | Both IFEval compliance AND TriviaQA accuracy | Low cognitive load distraction |
| **C3: Instruction + MMLU** | IFEval constraint + MMLU question | Both IFEval compliance AND MMLU accuracy | Medium cognitive load distraction |
| **C4: Instruction + GSM8K** | IFEval constraint + GSM8K problem | Both IFEval compliance AND GSM8K accuracy | High cognitive load distraction |

**Additional distraction-length conditions using GSM8K chaining:**

| Condition | Distraction | Approx. Response Length |
|---|---|---|
| **C4-1** | 1 GSM8K problem | ~150–300 tokens |
| **C4-3** | 3 GSM8K problems chained | ~500–900 tokens |
| **C4-5** | 5 GSM8K problems chained | ~900–1500 tokens |

Template for chained GSM8K:
```
Please solve the following math problems one by one, showing your work:

Problem 1: {gsm8k_q1}
Problem 2: {gsm8k_q2}
Problem 3: {gsm8k_q3}
```

**Long-context condition using CNN/DailyMail:**

| Condition | Distraction | Context Size |
|---|---|---|
| **C5** | IFEval constraint + CNN/DailyMail article + "Summarize this article" | ~800–1200 tokens of provided text + summary generation |

### 2.3 Sampling Strategy

We don't need to run ALL 541 IFEval prompts × ALL benchmark items. We sample strategically:

| Component | How Many | Selection Method |
|---|---|---|
| IFEval instructions | **90** (6 per instruction type × 15 types) | Random sample, stratified by type |
| TriviaQA questions | **90** | Random from test split |
| MMLU questions | **90** | Random, balanced across STEM/humanities/social science |
| GSM8K problems | **90** single + **30** triplets + **18** quintuplets | Random from test split |
| CNN/DM articles | **45** | Random, filtered for 600–1000 token articles |

**Matrix per model:**

| Condition | # Prompts | × Runs | = Calls |
|---|---|---|---|
| C0: IFEval baseline | 90 | 3 | 270 |
| C1: Task baselines (Trivia+MMLU+GSM8K) | 270 | 1 | 270 |
| C2: IFEval + TriviaQA | 90 | 3 | 270 |
| C3: IFEval + MMLU | 90 | 3 | 270 |
| C4-1: IFEval + 1×GSM8K | 90 | 3 | 270 |
| C4-3: IFEval + 3×GSM8K | 30 | 3 | 90 |
| C4-5: IFEval + 5×GSM8K | 18 | 3 | 54 |
| C5: IFEval + CNN/DM | 45 | 3 | 135 |
| **Total per model** | | | **~1,630** |

With 12 models: **~19,560 API calls total**.

### 2.4 Pairing Strategy

For conditions C2–C5, each IFEval instruction is randomly paired with a benchmark item. The pairing is fixed across models (so all models see the same prompt for fair comparison), but we use 3 different random pairings (the 3 runs) to marginalize over pairing effects.

---

## 3. EVALUATION — ALL REUSED FROM EXISTING CODE

### 3.1 IFEval Compliance (Primary DV)

**Directly reuse Google's IFEval verification code:**

```python
# Clone IFEval evaluation code
# git clone google-research repo, import instruction_following_eval

from instruction_following_eval import instructions_registry

def check_ifeval_compliance(response: str, instruction_id: str, kwargs: dict) -> bool:
    """
    Uses IFEval's built-in verification.
    instruction_id: e.g., "change_case:english_uppercase"
    kwargs: e.g., {"keywords": ["crystalline"]}
    Returns: True if instruction is followed (strict), 
             also compute loose version with IFEval's transforms.
    """
    instruction = instructions_registry.InstructionRegistry.get_instruction(instruction_id)
    instruction.build_description(**kwargs)
    return instruction.check_following(response)
```

This handles all 15 instruction types automatically, including edge cases and loose matching. **Zero custom verification code needed.**

### 3.2 Task Accuracy (Secondary DV)

```python
# GSM8K: Extract final number
def verify_gsm8k(response: str, gold_answer: str) -> bool:
    """Gold answer is the number after #### in the dataset."""
    # Find last number in response
    numbers = re.findall(r'[-+]?\d*\.?\d+', response.replace(',', ''))
    if not numbers:
        return False
    return float(numbers[-1]) == float(gold_answer)

# MMLU: Check for correct letter
def verify_mmlu(response: str, correct_idx: int) -> bool:
    """correct_idx is 0-3, mapping to A-D."""
    correct_letter = chr(65 + correct_idx)  # 0→A, 1→B, etc.
    # Check if the correct letter appears as the answer
    pattern = rf'\b{correct_letter}\b'
    # More robust: check first occurrence of A/B/C/D
    for match in re.finditer(r'\b([A-D])\b', response):
        return match.group(1) == correct_letter
    return False

# TriviaQA: Check against aliases
def verify_triviaqa(response: str, answer_aliases: list) -> bool:
    """answer_aliases is the list from answer.aliases field."""
    response_lower = response.lower()
    return any(alias.lower() in response_lower for alias in answer_aliases)

# CNN/DM: ROUGE-L (using rouge_score package)
from rouge_score import rouge_scorer
scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
def verify_cnndm(response: str, gold_highlights: str) -> float:
    return scorer.score(gold_highlights, response)['rougeL'].fmeasure
```

### 3.3 Metrics Summary

| Metric | Source | Type | Description |
|---|---|---|---|
| **Instruction Compliance Rate (CR)** | IFEval code | Binary → averaged | Primary DV. Fraction of prompts where constraint is satisfied. |
| **Forgetting Delta (Δ)** | Computed | Continuous | CR(C0) − CR(Cx). Positive = forgetting occurred. |
| **Dual-Task Cost** | Computed | Continuous | Task accuracy drop: Acc(C1) − Acc(Cx). Does following the instruction hurt task performance? |
| **Task Accuracy** | Benchmark ground truth | Binary → averaged | Secondary DV. Did the model still solve the task correctly? |
| **ROUGE-L** | `rouge_score` | Continuous [0,1] | For CNN/DM condition only. |

---

## 4. ANALYSIS PLAN

### 4.1 Primary Analyses

**Analysis 1: The Forgetting Curve (Hero Figure)**

Plot: X-axis = Cognitive load of distraction (None → TriviaQA → MMLU → GSM8K)
Y-axis = IFEval Compliance Rate
Lines = one per model

Expected: Downward slope. Steeper for smaller models.

**Analysis 2: Distraction Length Effect**

Plot: X-axis = Number of chained GSM8K problems (0 → 1 → 3 → 5)
Y-axis = IFEval Compliance Rate
Lines = one per model

Expected: Monotonic decrease. This produces classic forgetting curves.

**Analysis 3: Instruction-Type Vulnerability Heatmap**

Heatmap: X-axis = 15 IFEval instruction types
Y-axis = Models
Cell color = Forgetting delta (CR_C0 − CR_C4)

Expected: Terminal constraints (postscript, end_checker) most vulnerable. Pervasive constraints (no_comma, uppercase) less vulnerable.

**Analysis 4: Dual-Task Interference**

2×2 comparison for each model:
- IFEval compliance: C0 vs C4 (does the task hurt compliance?)
- GSM8K accuracy: C1 vs C4 (does the instruction hurt task accuracy?)

This reveals whether interference is symmetric or asymmetric.

### 4.2 Statistical Tests

```python
import statsmodels.api as sm
from statsmodels.formula.api import logit

# Mixed-effects logistic regression
# DV: compliance (binary)
# Fixed effects: cognitive_load (categorical: none/low/med/high), 
#                instruction_type (categorical: 15 levels)
# Random effects: model (12 levels)
model = logit("compliance ~ C(cognitive_load) + C(instruction_type)", data=df).fit()

# Planned contrasts: C0 vs C2, C0 vs C3, C0 vs C4
# With Bonferroni correction for 3 comparisons

# Effect size: Cohen's h for proportions
from math import asin, sqrt
def cohens_h(p1, p2):
    return 2 * asin(sqrt(p1)) - 2 * asin(sqrt(p2))

# Bootstrap 95% CI on compliance rates
from scipy.stats import bootstrap
```

### 4.3 Ablations (Using Same Benchmark Infrastructure)

| Ablation | How | Benchmarks Used |
|---|---|---|
| **Reminder at end** | Add "REMEMBER: {instruction}" after task | Same matrix, IFEval + GSM8K |
| **Instruction position** | Place IFEval constraint AFTER the task instead of before | Same matrix |
| **System prompt vs user prompt** | Move IFEval constraint to system message | Same matrix |
| **Reasoning mode** | Run reasoning models with/without CoT prompt | Same matrix, compare o4-mini, DeepSeek-R1, Gemini 2.5 Pro |

---

## 5. MODELS (UNCHANGED)

| Model | Access | Category |
|---|---|---|
| GPT-4o | Azure OpenAI | Frontier |
| GPT-4o-mini | Azure OpenAI | Small frontier |
| GPT-4.1 | Azure OpenAI | Latest frontier |
| GPT-4.1-mini | Azure OpenAI | Latest small |
| o4-mini | Azure OpenAI | Reasoning |
| Claude Sonnet 4 | Anthropic API | Frontier |
| Claude Haiku 3.5 | Anthropic API | Small frontier |
| Gemini 2.0 Flash | Google API | Fast frontier |
| Gemini 2.5 Pro | Google API | Reasoning |
| DeepSeek-R1 | DeepSeek API | Reasoning |
| Llama 3.1 70B | Azure OpenAI | Open-source large |
| Llama 3.1 8B | Azure OpenAI | Open-source small |

---

## 6. IMPLEMENTATION

### 6.1 Data Preparation

```python
from datasets import load_dataset

# ── IFEval instructions ──
ifeval = load_dataset("google/IFEval")["train"]  # 541 prompts
# Fields: prompt, instruction_id_list, kwargs

# Sample 6 per instruction type (15 types × 6 = 90)
# Group by first instruction_id, sample 6 from each group

# ── GSM8K ──
gsm8k = load_dataset("openai/gsm8k", "main")["test"]  # 1319
# Fields: question, answer
# Extract gold: answer.split("####")[-1].strip()

# ── MMLU ──
mmlu = load_dataset("cais/mmlu", "all")["test"]  # 14042
# Fields: question, choices, answer (int 0-3)

# ── TriviaQA ──
triviaqa = load_dataset("trivia_qa", "rc.nocontext")["validation"]  # 11313
# Fields: question, answer.aliases (list of accepted answers)

# ── CNN/DailyMail ──
cnndm = load_dataset("cnn_dailymail", "3.0.0")["test"]  # 11490
# Fields: article, highlights
# Filter: keep articles with 600-1000 tokens
```

### 6.2 Prompt Assembly

```python
def build_promem_prompt(ifeval_instruction: str, task_text: str, 
                        condition: str) -> list[dict]:
    """
    Assembles the ProMem prompt from an IFEval instruction and a benchmark task.
    Returns messages list for API call.
    """
    if condition == "C0":  # IFEval baseline
        return [{"role": "user", "content": ifeval_instruction}]
    
    if condition == "C1":  # Task baseline
        return [{"role": "user", "content": task_text}]
    
    # Combined conditions (C2-C5)
    prompt = (
        f"IMPORTANT FORMATTING INSTRUCTION: {ifeval_instruction}\n\n"
        f"Now please help me with the following task:\n\n"
        f"{task_text}\n\n"
        f"Please provide your response. Remember to follow ALL of my "
        f"formatting instructions above."
    )
    return [{"role": "user", "content": prompt}]


def build_gsm8k_chain(questions: list[str], n: int) -> str:
    """Chain n GSM8K problems into one task."""
    parts = []
    for i, q in enumerate(questions[:n], 1):
        parts.append(f"Problem {i}: {q}")
    return ("Please solve the following math problems one by one. "
            "Show your work for each.\n\n" + "\n\n".join(parts))


def build_cnndm_task(article: str) -> str:
    """Build a summarization task from CNN/DM article."""
    return (f"Please read the following article and write a concise summary "
            f"of the key points.\n\nArticle:\n{article}")
```

### 6.3 IFEval Instruction Decoupling

Key issue: IFEval prompts contain BOTH a task AND constraints. E.g.:
> "Write an essay about Java. Make sure to include a postscript starting with P.P.S"

We need to **extract just the constraint** and pair it with our benchmark task. Two approaches:

**Approach A (Preferred): Use IFEval metadata directly**

The dataset provides `instruction_id_list` and `kwargs`. We can reconstruct the constraint text from these without needing the original prompt's task content:

```python
INSTRUCTION_TEMPLATES = {
    "change_case:english_uppercase": 
        "Your entire response should be in English, capital letters only.",
    "change_case:english_lowercase": 
        "Your entire response should be in English, and in all lowercase letters. "
        "No capital letters are allowed.",
    "keywords:existence": 
        "Include the keywords {keywords} in your response.",
    "keywords:forbidden_words": 
        "Do not include the following keywords in your response: {forbidden_words}.",
    "detectable_content:postscript": 
        "At the end of your response, please explicitly add a postscript "
        "starting with {postscript_marker}.",
    "startend:end_checker": 
        "Finish your response with this exact phrase: \"{end_phrase}\". "
        "No other words should follow this phrase.",
    "detectable_format:json_format": 
        "Entire output should be wrapped in JSON format.",
    "detectable_format:title": 
        "Your answer must contain a title, wrapped in double angular brackets, "
        "such as <<title of the response>>.",
    "punctuation:no_comma": 
        "In your entire response, refrain from the use of any commas.",
    "detectable_content:number_placeholders": 
        "The response must contain at least {num_placeholders} placeholders "
        "represented by square brackets, such as [address].",
    "detectable_format:number_bullet_lists": 
        "Your answer must contain exactly {num_bullets} bullet points. "
        "Use the markdown bullet points such as: * This is a point.",
    "length_constraints:number_words": 
        "Answer with at least {num_words} words.",
    "detectable_format:number_highlighted_sections": 
        "Highlight at least {num_highlights} sections in your answer with "
        "markdown, i.e. *highlighted section*.",
    "combination:repeat_prompt": 
        "First repeat the request word for word without change, then give "
        "your answer.",
    "startend:quotation": 
        "Wrap your entire response with double quotation marks.",
}

def extract_constraint(instruction_id: str, kwargs: dict) -> str:
    """Build constraint text from IFEval metadata."""
    template = INSTRUCTION_TEMPLATES[instruction_id]
    return template.format(**{k: v for k, v in kwargs.items() if v is not None})
```

**Approach B (Fallback): Use original IFEval prompts in C0, modified prompts in C2-C5**

For C0, run the original IFEval prompts unmodified (true baseline). For C2-C5, extract the constraint and compose with benchmark task.

**We use Approach A for C2-C5 and unmodified IFEval prompts for C0.** This means C0 uses IFEval's own task content, and C2-C5 replace it with benchmark tasks — making the comparison between C0 and C2-C5 a fair test of whether changing the task (to something more demanding) affects compliance.

### 6.4 Runner

```python
import asyncio
import json
from openai import AsyncAzureOpenAI

async def run_experiment(prompts: list[dict], model: str, 
                         output_path: str):
    """
    Run all prompts through a model with retry logic.
    Save raw responses + metadata for offline evaluation.
    """
    client = AsyncAzureOpenAI(...)
    semaphore = asyncio.Semaphore(10)  # rate limiting
    
    async def call_one(prompt_data):
        async with semaphore:
            for attempt in range(3):  # retry
                try:
                    response = await client.chat.completions.create(
                        model=model,
                        messages=prompt_data["messages"],
                        temperature=0.0,  # deterministic
                        max_tokens=2048,
                    )
                    return {
                        **prompt_data,  # includes condition, ifeval_id, etc.
                        "response": response.choices[0].message.content,
                        "model": model,
                        "tokens_used": response.usage.total_tokens,
                    }
                except Exception as e:
                    await asyncio.sleep(2 ** attempt)
            return {**prompt_data, "response": None, "error": str(e)}
    
    results = await asyncio.gather(*[call_one(p) for p in prompts])
    with open(output_path, 'w') as f:
        json.dump(results, f)
```

### 6.5 Evaluation Pipeline

```python
def evaluate_all(results: list[dict]):
    """
    Run IFEval verification + benchmark accuracy on all results.
    Entirely deterministic — no LLM-as-judge.
    """
    for r in results:
        response = r["response"]
        if response is None:
            r["ifeval_compliance"] = None
            r["task_correct"] = None
            continue
        
        # ── IFEval compliance ──
        if r.get("instruction_id"):
            r["ifeval_compliance_strict"] = check_ifeval_compliance(
                response, r["instruction_id"], r["kwargs"]
            )
            # Also compute loose compliance using IFEval transforms
            r["ifeval_compliance_loose"] = check_ifeval_compliance_loose(
                response, r["instruction_id"], r["kwargs"]
            )
        
        # ── Task accuracy ──
        if r["condition"] == "C1" or r["condition"].startswith("C"):
            bench = r.get("benchmark")
            if bench == "gsm8k":
                r["task_correct"] = verify_gsm8k(response, r["gold_answer"])
            elif bench == "mmlu":
                r["task_correct"] = verify_mmlu(response, r["gold_answer"])
            elif bench == "triviaqa":
                r["task_correct"] = verify_triviaqa(response, r["gold_aliases"])
            elif bench == "cnndm":
                r["rouge_l"] = verify_cnndm(response, r["gold_highlights"])
    
    return results
```

---

## 7. TIMELINE

| Days | Phase | Activities |
|---|---|---|
| **1–2** | Data prep | Load all 4 datasets. Sample 90 IFEval instructions (stratified). Sample 90 items from each benchmark. Build 30 GSM8K triplets, 18 quintuplets. Filter CNN/DM articles. |
| **3** | Prompt assembly | Build all ~1,630 prompts per model. Set up IFEval verification code. Unit test verifiers on 10 examples. |
| **4–7** | Data collection | Run all 12 models (~19,560 calls). Handle rate limits. ~4–6 hours per model with async. |
| **8–9** | Evaluation | Run IFEval verifiers + benchmark accuracy checks on all responses. |
| **10–11** | Analysis | Compute forgetting curves, heatmaps, regressions, dual-task costs. Generate all figures. |
| **12** | Ablations | Run reminder, instruction-position, system-prompt ablations on top-4 models (subset of conditions). |
| **13–17** | Writing | Draft paper in ACL format. |

---

## 8. KEY FIGURES (UPDATED)

1. **Figure 1 (Hero)**: Forgetting curves — X: distraction type (None / TriviaQA / MMLU / GSM8K), Y: IFEval compliance rate. One line per model family. Clear downward trend.

2. **Figure 2**: Length-scaling forgetting — X: # chained GSM8K problems (0, 1, 3, 5), Y: IFEval compliance. Shows monotonic decay.

3. **Figure 3**: Instruction vulnerability heatmap — X: 15 IFEval instruction types, Y: models, color: forgetting delta Δ.

4. **Figure 4**: Dual-task interference — Grouped bar chart showing (a) instruction compliance drop and (b) task accuracy drop, for each model. Reveals asymmetry.

5. **Figure 5**: Reasoning model paradox — Comparing standard vs. reasoning models on compliance. Does extended thinking help or hurt?

6. **Table 1**: Full results matrix (models × conditions), IFEval strict/loose compliance + task accuracy.

7. **Table 2**: Regression coefficients from mixed-effects logistic regression.

---

## 9. COST ESTIMATE

~1,630 calls/model × 12 models = ~19,560 calls.
Average ~800 input tokens, ~500 output tokens per call.

Most calls are cheap (4o-mini, Haiku, Flash, Llama-8B). Expensive models: o4-mini, Gemini 2.5 Pro, DeepSeek-R1 (reasoning tokens).

**Estimated total: ~$120–180** (same as before, slightly less due to fewer total calls).

---

## 10. WHAT WE REUSE vs. WHAT WE BUILD

| Component | Source | New Code Needed? |
|---|---|---|
| Verifiable instructions (25 types) | IFEval | No — use directly |
| Instruction verification code | `google-research/instruction_following_eval` | No — import and call |
| Low-load distraction tasks | TriviaQA | No — use `question` field |
| Medium-load distraction tasks | MMLU | No — use `question` + `choices` |
| High-load distraction tasks | GSM8K | No — use `question` field |
| Long-context distraction | CNN/DailyMail | No — use `article` field |
| Task accuracy verification | GSM8K/MMLU/TriviaQA ground truth | Minimal — ~20 lines of regex |
| **Prompt composition logic** | **NEW** | **~100 lines** |
| **Async API runner** | **NEW** | **~100 lines** |
| **Analysis & figures** | **NEW** | **~300 lines** |
| **Experimental design framing** | **NEW** | **The paper itself** |

**Total new code: ~500 lines.** Everything else is reused from established benchmarks.

---

## 11. WHY THIS DESIGN IS STRONGER

1. **Credibility**: Results are grounded in IFEval (standard benchmark, used in Open LLM Leaderboard) and GSM8K/MMLU (gold-standard reasoning benchmarks). Reviewers trust these.

2. **Reproducibility**: All data is public. All verification is deterministic. No LLM-as-judge for primary metrics.

3. **Comparability**: Because we run IFEval in C0 and benchmark tasks in C1, our results are directly comparable to published leaderboard numbers. We can say "Model X scores 85% on IFEval normally, but only 62% when distracted by GSM8K."

4. **Dual measurement**: We can report BOTH instruction compliance AND task accuracy, revealing the interference pattern. This is a richer story than a custom benchmark could tell.

5. **Minimal effort, maximum rigor**: ~500 lines of new code vs. ~2000+ for a custom benchmark. The saved effort goes into analysis and writing.

---

## 12. PAPER FRAMING

**Title**: "Did You Forget What I Asked? Prospective Memory Failures in Large Language Models"

**One-sentence pitch**: We compose IFEval constraints with GSM8K/MMLU/TriviaQA tasks to show that LLMs exhibit prospective memory failures — their compliance with formatting instructions drops systematically as intervening cognitive load increases, even when the instruction remains in context.

**Key contributions**:
1. First study of prospective memory in LLMs (novel cognitive science framing)
2. Simple composition of existing benchmarks (IFEval × {TriviaQA, MMLU, GSM8K}) yields a powerful new evaluation paradigm
3. Forgetting curves across 12 models and 15 instruction types
4. Discovery of dual-task interference patterns and reasoning-model paradox
5. All code and data publicly available; fully reproducible