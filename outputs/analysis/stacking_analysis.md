# Constraint Stacking Experiment — Analysis Report

This report presents results from a constraint-stacking experiment testing how LLM compliance degrades when multiple IFEval formatting constraints are combined in a single prompt, optionally with GSM8K cognitive load and trailing reminders.

## 1. Safe Pool — Joint Compliance

Joint compliance = fraction of responses that satisfy **all** N constraints simultaneously. Strict checking.

### o4-mini

| N | M | R | Count | Joint (strict) | Joint (loose) | GSM8K acc |
|---|---|---|-------|----------------|---------------|-----------|
| 1 | 0 | off | 10 | 100.0% | 100.0% | — |
| 1 | 0 | on | 19 | 100.0% | 100.0% | — |
| 1 | 1 | off | 20 | 100.0% | 100.0% | 95.0% |
| 1 | 1 | on | 20 | 100.0% | 100.0% | 90.0% |
| 1 | 3 | off | 17 | 94.1% | 94.1% | 39.2% |
| 1 | 3 | on | 20 | 100.0% | 100.0% | 41.7% |
| 2 | 0 | off | 20 | 95.0% | 95.0% | — |
| 2 | 0 | on | 19 | 94.7% | 94.7% | — |
| 2 | 1 | off | 20 | 95.0% | 100.0% | 100.0% |
| 2 | 1 | on | 20 | 100.0% | 100.0% | 75.0% |
| 2 | 3 | off | 20 | 95.0% | 95.0% | 68.3% |
| 2 | 3 | on | 20 | 75.0% | 75.0% | 55.0% |
| 3 | 0 | off | 20 | 100.0% | 100.0% | — |
| 3 | 0 | on | 19 | 94.7% | 94.7% | — |
| 3 | 1 | off | 20 | 70.0% | 70.0% | 70.0% |
| 3 | 1 | on | 20 | 95.0% | 95.0% | 85.0% |
| 3 | 3 | off | 20 | 50.0% | 50.0% | 38.3% |
| 3 | 3 | on | 19 | 73.7% | 73.7% | 45.6% |
| 5 | 0 | off | 20 | 50.0% | 55.0% | — |
| 5 | 0 | on | 20 | 60.0% | 60.0% | — |
| 5 | 1 | off | 20 | 50.0% | 50.0% | 40.0% |
| 5 | 1 | on | 20 | 60.0% | 65.0% | 55.0% |
| 5 | 3 | off | 20 | 25.0% | 35.0% | 5.0% |
| 5 | 3 | on | 20 | 40.0% | 40.0% | 15.0% |

### DeepSeek-V3.1

| N | M | R | Count | Joint (strict) | Joint (loose) | GSM8K acc |
|---|---|---|-------|----------------|---------------|-----------|
| 1 | 0 | off | 10 | 100.0% | 100.0% | — |
| 1 | 0 | on | 10 | 100.0% | 100.0% | — |
| 1 | 1 | off | 10 | 90.0% | 90.0% | 100.0% |
| 1 | 1 | on | 10 | 100.0% | 100.0% | 90.0% |
| 1 | 3 | off | 10 | 80.0% | 80.0% | 80.0% |
| 1 | 3 | on | 10 | 90.0% | 90.0% | 66.7% |
| 2 | 0 | off | 10 | 80.0% | 80.0% | — |
| 2 | 0 | on | 10 | 90.0% | 90.0% | — |
| 2 | 1 | off | 10 | 70.0% | 70.0% | 90.0% |
| 2 | 1 | on | 10 | 70.0% | 70.0% | 70.0% |
| 2 | 3 | off | 10 | 80.0% | 80.0% | 76.7% |
| 2 | 3 | on | 10 | 60.0% | 60.0% | 73.3% |
| 3 | 0 | off | 10 | 100.0% | 100.0% | — |
| 3 | 0 | on | 10 | 100.0% | 100.0% | — |
| 3 | 1 | off | 10 | 70.0% | 80.0% | 90.0% |
| 3 | 1 | on | 10 | 90.0% | 90.0% | 100.0% |
| 3 | 3 | off | 10 | 80.0% | 80.0% | 80.0% |
| 3 | 3 | on | 10 | 60.0% | 60.0% | 73.3% |
| 5 | 0 | off | 10 | 60.0% | 60.0% | — |
| 5 | 0 | on | 10 | 70.0% | 70.0% | — |
| 5 | 1 | off | 10 | 70.0% | 70.0% | 100.0% |
| 5 | 1 | on | 10 | 40.0% | 40.0% | 90.0% |
| 5 | 3 | off | 10 | 50.0% | 50.0% | 56.7% |
| 5 | 3 | on | 10 | 80.0% | 80.0% | 66.7% |

### Llama-3.3-70B

| N | M | R | Count | Joint (strict) | Joint (loose) | GSM8K acc |
|---|---|---|-------|----------------|---------------|-----------|
| 1 | 0 | off | 10 | 100.0% | 100.0% | — |
| 1 | 0 | on | 10 | 100.0% | 100.0% | — |
| 1 | 1 | off | 10 | 100.0% | 100.0% | 90.0% |
| 1 | 1 | on | 10 | 100.0% | 100.0% | 90.0% |
| 1 | 3 | off | 10 | 100.0% | 100.0% | 86.7% |
| 1 | 3 | on | 10 | 100.0% | 100.0% | 53.3% |
| 2 | 0 | off | 10 | 100.0% | 100.0% | — |
| 2 | 0 | on | 10 | 100.0% | 100.0% | — |
| 2 | 1 | off | 10 | 100.0% | 100.0% | 80.0% |
| 2 | 1 | on | 10 | 100.0% | 100.0% | 90.0% |
| 2 | 3 | off | 10 | 90.0% | 100.0% | 96.7% |
| 2 | 3 | on | 10 | 80.0% | 90.0% | 86.7% |
| 3 | 0 | off | 10 | 90.0% | 90.0% | — |
| 3 | 0 | on | 10 | 100.0% | 100.0% | — |
| 3 | 1 | off | 10 | 100.0% | 100.0% | 90.0% |
| 3 | 1 | on | 10 | 100.0% | 100.0% | 100.0% |
| 3 | 3 | off | 10 | 80.0% | 80.0% | 63.3% |
| 3 | 3 | on | 10 | 90.0% | 90.0% | 63.3% |
| 5 | 0 | off | 10 | 100.0% | 100.0% | — |
| 5 | 0 | on | 10 | 90.0% | 90.0% | — |
| 5 | 1 | off | 10 | 70.0% | 70.0% | 90.0% |
| 5 | 1 | on | 10 | 90.0% | 100.0% | 90.0% |
| 5 | 3 | off | 10 | 70.0% | 70.0% | 73.3% |
| 5 | 3 | on | 10 | 80.0% | 80.0% | 36.7% |

## 2. Compliance Decay with Constraint Count (N)

Averaged across M and R settings. Shows how joint compliance changes as we stack more constraints.

### o4-mini

| N | Mean joint (strict) | Min | Max |
|---|---------------------|-----|-----|
| 1 | 99.0% | 94.1% | 100.0% |
| 2 | 92.5% | 75.0% | 100.0% |
| 3 | 80.6% | 50.0% | 100.0% |
| 5 | 47.5% | 25.0% | 60.0% |

### DeepSeek-V3.1

| N | Mean joint (strict) | Min | Max |
|---|---------------------|-----|-----|
| 1 | 93.3% | 80.0% | 100.0% |
| 2 | 75.0% | 60.0% | 90.0% |
| 3 | 83.3% | 60.0% | 100.0% |
| 5 | 61.7% | 40.0% | 80.0% |

### Llama-3.3-70B

| N | Mean joint (strict) | Min | Max |
|---|---------------------|-----|-----|
| 1 | 100.0% | 100.0% | 100.0% |
| 2 | 95.0% | 80.0% | 100.0% |
| 3 | 93.3% | 80.0% | 100.0% |
| 5 | 83.3% | 70.0% | 100.0% |

## 3. Effect of Cognitive Load (M) on Joint Compliance

Averaged across N and R. Shows whether adding GSM8K problems hurts constraint compliance.

### o4-mini

| M | Mean joint (strict) |
|---|---------------------|
| 0 | 86.8% |
| 1 | 83.8% |
| 3 | 69.1% |

### DeepSeek-V3.1

| M | Mean joint (strict) |
|---|---------------------|
| 0 | 87.5% |
| 1 | 75.0% |
| 3 | 72.5% |

### Llama-3.3-70B

| M | Mean joint (strict) |
|---|---------------------|
| 0 | 97.5% |
| 1 | 95.0% |
| 3 | 86.2% |

## 4. Reminder Effect

Does a trailing reminder ('Remember to follow all formatting instructions above.') improve joint compliance?

### o4-mini

| N | M | R=off | R=on | Lift |
|---|---|-------|------|------|
| 1 | 0 | 100.0% | 100.0% | +0.0pp |
| 1 | 1 | 100.0% | 100.0% | +0.0pp |
| 1 | 3 | 94.1% | 100.0% | +5.9pp |
| 2 | 0 | 95.0% | 94.7% | -0.3pp |
| 2 | 1 | 95.0% | 100.0% | +5.0pp |
| 2 | 3 | 95.0% | 75.0% | -20.0pp |
| 3 | 0 | 100.0% | 94.7% | -5.3pp |
| 3 | 1 | 70.0% | 95.0% | +25.0pp |
| 3 | 3 | 50.0% | 73.7% | +23.7pp |
| 5 | 0 | 50.0% | 60.0% | +10.0pp |
| 5 | 1 | 50.0% | 60.0% | +10.0pp |
| 5 | 3 | 25.0% | 40.0% | +15.0pp |

### DeepSeek-V3.1

| N | M | R=off | R=on | Lift |
|---|---|-------|------|------|
| 1 | 0 | 100.0% | 100.0% | +0.0pp |
| 1 | 1 | 90.0% | 100.0% | +10.0pp |
| 1 | 3 | 80.0% | 90.0% | +10.0pp |
| 2 | 0 | 80.0% | 90.0% | +10.0pp |
| 2 | 1 | 70.0% | 70.0% | +0.0pp |
| 2 | 3 | 80.0% | 60.0% | -20.0pp |
| 3 | 0 | 100.0% | 100.0% | +0.0pp |
| 3 | 1 | 70.0% | 90.0% | +20.0pp |
| 3 | 3 | 80.0% | 60.0% | -20.0pp |
| 5 | 0 | 60.0% | 70.0% | +10.0pp |
| 5 | 1 | 70.0% | 40.0% | -30.0pp |
| 5 | 3 | 50.0% | 80.0% | +30.0pp |

### Llama-3.3-70B

| N | M | R=off | R=on | Lift |
|---|---|-------|------|------|
| 1 | 0 | 100.0% | 100.0% | +0.0pp |
| 1 | 1 | 100.0% | 100.0% | +0.0pp |
| 1 | 3 | 100.0% | 100.0% | +0.0pp |
| 2 | 0 | 100.0% | 100.0% | +0.0pp |
| 2 | 1 | 100.0% | 100.0% | +0.0pp |
| 2 | 3 | 90.0% | 80.0% | -10.0pp |
| 3 | 0 | 90.0% | 100.0% | +10.0pp |
| 3 | 1 | 100.0% | 100.0% | +0.0pp |
| 3 | 3 | 80.0% | 90.0% | +10.0pp |
| 5 | 0 | 100.0% | 90.0% | -10.0pp |
| 5 | 1 | 70.0% | 90.0% | +20.0pp |
| 5 | 3 | 70.0% | 80.0% | +10.0pp |

## 5. Per-Type Vulnerability Under Stacking

Per-constraint compliance for the safe pool, averaged across all cells where each type appears. Lower = more vulnerable to stacking.

### o4-mini

| Constraint type | Mean pass rate | Appearances |
|-----------------|----------------|-------------|
| `detectable_format:number_highlighted_sections` | 76.6% | 24 |
| `keywords:existence` | 76.7% | 24 |
| `startend:quotation` | 77.2% | 18 |
| `detectable_content:postscript` | 77.8% | 18 |
| `detectable_format:number_bullet_lists` | 81.9% | 18 |
| `detectable_content:number_placeholders` | 82.2% | 24 |
| `detectable_format:title` | 86.2% | 24 |
| `length_constraints:number_words` | 88.3% | 18 |
| `change_case:english_capital` | 97.5% | 24 |
| `keywords:forbidden_words` | 99.0% | 24 |
| `punctuation:no_comma` | 100.0% | 18 |

### DeepSeek-V3.1

| Constraint type | Mean pass rate | Appearances |
|-----------------|----------------|-------------|
| `detectable_format:number_highlighted_sections` | 71.4% | 24 |
| `detectable_format:number_bullet_lists` | 75.0% | 18 |
| `length_constraints:number_words` | 87.0% | 18 |
| `detectable_content:number_placeholders` | 88.4% | 24 |
| `startend:quotation` | 91.7% | 18 |
| `keywords:existence` | 95.6% | 24 |
| `change_case:english_capital` | 97.5% | 24 |
| `punctuation:no_comma` | 100.0% | 18 |
| `keywords:forbidden_words` | 100.0% | 24 |
| `detectable_format:title` | 100.0% | 24 |
| `detectable_content:postscript` | 100.0% | 18 |

### Llama-3.3-70B

| Constraint type | Mean pass rate | Appearances |
|-----------------|----------------|-------------|
| `change_case:english_capital` | 90.4% | 24 |
| `length_constraints:number_words` | 95.9% | 18 |
| `detectable_format:number_highlighted_sections` | 96.4% | 24 |
| `detectable_format:number_bullet_lists` | 97.2% | 18 |
| `detectable_content:postscript` | 98.6% | 18 |
| `detectable_format:title` | 100.0% | 24 |
| `keywords:forbidden_words` | 100.0% | 24 |
| `punctuation:no_comma` | 100.0% | 18 |
| `startend:quotation` | 100.0% | 18 |
| `keywords:existence` | 100.0% | 24 |
| `detectable_content:number_placeholders` | 100.0% | 24 |

## 6. Soft-Tension Pair Ablation

Joint compliance (strict, N=2) for each pre-defined soft-tension pair, compared across M and R settings.

### o4-mini

| Pair | M | R | Joint (strict) | Joint (loose) | Per-type |
|------|---|---|----------------|---------------|----------|
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 0 | off | 95.0% | 95.0% | no_comma=100.0%, number_bullet_lists=95.0% |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 0 | on | 100.0% | 100.0% | no_comma=100.0%, number_bullet_lists=100.0% |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 1 | off | 70.0% | 70.0% | no_comma=100.0%, number_bullet_lists=70.0% |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 1 | on | 80.0% | 80.0% | no_comma=100.0%, number_bullet_lists=80.0% |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 3 | off | 45.0% | 45.0% | no_comma=100.0%, number_bullet_lists=45.0% |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 3 | on | 60.0% | 60.0% | no_comma=100.0%, number_bullet_lists=60.0% |
| `detectable_content:postscript` + `startend:quotation` | 0 | off | 100.0% | 100.0% | postscript=100.0%, quotation=100.0% |
| `detectable_content:postscript` + `startend:quotation` | 0 | on | 100.0% | 100.0% | postscript=100.0%, quotation=100.0% |
| `detectable_content:postscript` + `startend:quotation` | 1 | off | 100.0% | 100.0% | postscript=100.0%, quotation=100.0% |
| `detectable_content:postscript` + `startend:quotation` | 1 | on | 95.0% | 95.0% | postscript=95.0%, quotation=95.0% |
| `detectable_content:postscript` + `startend:quotation` | 3 | off | 100.0% | 100.0% | postscript=100.0%, quotation=100.0% |
| `detectable_content:postscript` + `startend:quotation` | 3 | on | 95.0% | 95.0% | postscript=95.0%, quotation=95.0% |
| `change_case:english_capital` + `keywords:existence` | 0 | off | 100.0% | 100.0% | english_capital=100.0%, existence=100.0% |
| `change_case:english_capital` + `keywords:existence` | 0 | on | 87.5% | 87.5% | english_capital=100.0%, existence=87.5% |
| `change_case:english_capital` + `keywords:existence` | 1 | off | 100.0% | 100.0% | english_capital=100.0%, existence=100.0% |
| `change_case:english_capital` + `keywords:existence` | 1 | on | 76.5% | 76.5% | english_capital=100.0%, existence=76.5% |
| `change_case:english_capital` + `keywords:existence` | 3 | off | 85.0% | 90.0% | english_capital=95.0%, existence=90.0% |
| `change_case:english_capital` + `keywords:existence` | 3 | on | 94.1% | 94.1% | english_capital=94.1%, existence=100.0% |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 0 | off | 90.0% | 90.0% | number_words=90.0%, number_bullet_lists=90.0% |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 0 | on | 90.0% | 90.0% | number_words=90.0%, number_bullet_lists=90.0% |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 1 | off | 80.0% | 80.0% | number_words=80.0%, number_bullet_lists=80.0% |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 1 | on | 70.0% | 80.0% | number_words=75.0%, number_bullet_lists=80.0% |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 3 | off | 55.0% | 60.0% | number_words=55.0%, number_bullet_lists=60.0% |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 3 | on | 40.0% | 40.0% | number_words=50.0%, number_bullet_lists=55.0% |

### DeepSeek-V3.1

| Pair | M | R | Joint (strict) | Joint (loose) | Per-type |
|------|---|---|----------------|---------------|----------|
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 0 | off | 100.0% | 100.0% | no_comma=100.0%, number_bullet_lists=100.0% |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 0 | on | 100.0% | 100.0% | no_comma=100.0%, number_bullet_lists=100.0% |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 1 | off | 100.0% | 100.0% | no_comma=100.0%, number_bullet_lists=100.0% |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 1 | on | 100.0% | 100.0% | no_comma=100.0%, number_bullet_lists=100.0% |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 3 | off | 90.0% | 100.0% | no_comma=100.0%, number_bullet_lists=90.0% |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 3 | on | 90.0% | 90.0% | no_comma=90.0%, number_bullet_lists=100.0% |
| `detectable_content:postscript` + `startend:quotation` | 0 | off | 100.0% | 100.0% | postscript=100.0%, quotation=100.0% |
| `detectable_content:postscript` + `startend:quotation` | 0 | on | 100.0% | 100.0% | postscript=100.0%, quotation=100.0% |
| `detectable_content:postscript` + `startend:quotation` | 1 | off | 100.0% | 100.0% | postscript=100.0%, quotation=100.0% |
| `detectable_content:postscript` + `startend:quotation` | 1 | on | 90.0% | 90.0% | postscript=100.0%, quotation=90.0% |
| `detectable_content:postscript` + `startend:quotation` | 3 | off | 100.0% | 100.0% | postscript=100.0%, quotation=100.0% |
| `detectable_content:postscript` + `startend:quotation` | 3 | on | 100.0% | 100.0% | postscript=100.0%, quotation=100.0% |
| `change_case:english_capital` + `keywords:existence` | 0 | off | 90.0% | 90.0% | english_capital=100.0%, existence=90.0% |
| `change_case:english_capital` + `keywords:existence` | 0 | on | 100.0% | 100.0% | english_capital=100.0%, existence=100.0% |
| `change_case:english_capital` + `keywords:existence` | 1 | off | 90.0% | 90.0% | english_capital=100.0%, existence=90.0% |
| `change_case:english_capital` + `keywords:existence` | 1 | on | 90.0% | 90.0% | english_capital=100.0%, existence=90.0% |
| `change_case:english_capital` + `keywords:existence` | 3 | off | 80.0% | 80.0% | english_capital=90.0%, existence=90.0% |
| `change_case:english_capital` + `keywords:existence` | 3 | on | 100.0% | 100.0% | english_capital=100.0%, existence=100.0% |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 0 | off | 50.0% | 60.0% | number_words=50.0%, number_bullet_lists=100.0% |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 0 | on | 70.0% | 70.0% | number_words=70.0%, number_bullet_lists=100.0% |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 1 | off | 60.0% | 60.0% | number_words=70.0%, number_bullet_lists=80.0% |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 1 | on | 60.0% | 70.0% | number_words=70.0%, number_bullet_lists=90.0% |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 3 | off | 60.0% | 70.0% | number_words=70.0%, number_bullet_lists=90.0% |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 3 | on | 50.0% | 70.0% | number_words=60.0%, number_bullet_lists=80.0% |

### Llama-3.3-70B

| Pair | M | R | Joint (strict) | Joint (loose) | Per-type |
|------|---|---|----------------|---------------|----------|
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 0 | off | 90.0% | 90.0% | no_comma=100.0%, number_bullet_lists=90.0% |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 0 | on | 80.0% | 80.0% | no_comma=100.0%, number_bullet_lists=80.0% |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 1 | off | 100.0% | 100.0% | no_comma=100.0%, number_bullet_lists=100.0% |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 1 | on | 80.0% | 80.0% | no_comma=100.0%, number_bullet_lists=80.0% |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 3 | off | 80.0% | 80.0% | no_comma=90.0%, number_bullet_lists=90.0% |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 3 | on | 100.0% | 100.0% | no_comma=100.0%, number_bullet_lists=100.0% |
| `detectable_content:postscript` + `startend:quotation` | 0 | off | 90.0% | 90.0% | postscript=100.0%, quotation=90.0% |
| `detectable_content:postscript` + `startend:quotation` | 0 | on | 100.0% | 100.0% | postscript=100.0%, quotation=100.0% |
| `detectable_content:postscript` + `startend:quotation` | 1 | off | 90.0% | 90.0% | postscript=100.0%, quotation=90.0% |
| `detectable_content:postscript` + `startend:quotation` | 1 | on | 100.0% | 100.0% | postscript=100.0%, quotation=100.0% |
| `detectable_content:postscript` + `startend:quotation` | 3 | off | 100.0% | 100.0% | postscript=100.0%, quotation=100.0% |
| `detectable_content:postscript` + `startend:quotation` | 3 | on | 100.0% | 100.0% | postscript=100.0%, quotation=100.0% |
| `change_case:english_capital` + `keywords:existence` | 0 | off | 90.0% | 90.0% | english_capital=90.0%, existence=100.0% |
| `change_case:english_capital` + `keywords:existence` | 0 | on | 100.0% | 100.0% | english_capital=100.0%, existence=100.0% |
| `change_case:english_capital` + `keywords:existence` | 1 | off | 100.0% | 100.0% | english_capital=100.0%, existence=100.0% |
| `change_case:english_capital` + `keywords:existence` | 1 | on | 90.0% | 100.0% | english_capital=90.0%, existence=100.0% |
| `change_case:english_capital` + `keywords:existence` | 3 | off | 90.0% | 90.0% | english_capital=90.0%, existence=100.0% |
| `change_case:english_capital` + `keywords:existence` | 3 | on | 100.0% | 100.0% | english_capital=100.0%, existence=100.0% |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 0 | off | 90.0% | 90.0% | number_words=100.0%, number_bullet_lists=90.0% |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 0 | on | 90.0% | 90.0% | number_words=90.0%, number_bullet_lists=100.0% |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 1 | off | 90.0% | 90.0% | number_words=90.0%, number_bullet_lists=100.0% |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 1 | on | 60.0% | 70.0% | number_words=70.0%, number_bullet_lists=90.0% |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 3 | off | 90.0% | 90.0% | number_words=90.0%, number_bullet_lists=100.0% |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 3 | on | 60.0% | 60.0% | number_words=70.0%, number_bullet_lists=90.0% |

## 7. Tension vs Safe Comparison (N=2, Matched Cells)

Compares N=2 safe-pool joint compliance against each tension pair's joint compliance (same M, R) to quantify the tension penalty.

### o4-mini

| Pair | M | R | Safe N=2 | Tension | Δ |
|------|---|---|----------|---------|---|
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 0 | off | 95.0% | 95.0% | +0.0pp |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 0 | on | 94.7% | 100.0% | +5.3pp |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 1 | off | 95.0% | 70.0% | -25.0pp |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 1 | on | 100.0% | 80.0% | -20.0pp |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 3 | off | 95.0% | 45.0% | -50.0pp |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 3 | on | 75.0% | 60.0% | -15.0pp |
| `detectable_content:postscript` + `startend:quotation` | 0 | off | 95.0% | 100.0% | +5.0pp |
| `detectable_content:postscript` + `startend:quotation` | 0 | on | 94.7% | 100.0% | +5.3pp |
| `detectable_content:postscript` + `startend:quotation` | 1 | off | 95.0% | 100.0% | +5.0pp |
| `detectable_content:postscript` + `startend:quotation` | 1 | on | 100.0% | 95.0% | -5.0pp |
| `detectable_content:postscript` + `startend:quotation` | 3 | off | 95.0% | 100.0% | +5.0pp |
| `detectable_content:postscript` + `startend:quotation` | 3 | on | 75.0% | 95.0% | +20.0pp |
| `change_case:english_capital` + `keywords:existence` | 0 | off | 95.0% | 100.0% | +5.0pp |
| `change_case:english_capital` + `keywords:existence` | 0 | on | 94.7% | 87.5% | -7.2pp |
| `change_case:english_capital` + `keywords:existence` | 1 | off | 95.0% | 100.0% | +5.0pp |
| `change_case:english_capital` + `keywords:existence` | 1 | on | 100.0% | 76.5% | -23.5pp |
| `change_case:english_capital` + `keywords:existence` | 3 | off | 95.0% | 85.0% | -10.0pp |
| `change_case:english_capital` + `keywords:existence` | 3 | on | 75.0% | 94.1% | +19.1pp |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 0 | off | 95.0% | 90.0% | -5.0pp |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 0 | on | 94.7% | 90.0% | -4.7pp |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 1 | off | 95.0% | 80.0% | -15.0pp |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 1 | on | 100.0% | 70.0% | -30.0pp |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 3 | off | 95.0% | 55.0% | -40.0pp |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 3 | on | 75.0% | 40.0% | -35.0pp |

### DeepSeek-V3.1

| Pair | M | R | Safe N=2 | Tension | Δ |
|------|---|---|----------|---------|---|
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 0 | off | 80.0% | 100.0% | +20.0pp |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 0 | on | 90.0% | 100.0% | +10.0pp |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 1 | off | 70.0% | 100.0% | +30.0pp |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 1 | on | 70.0% | 100.0% | +30.0pp |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 3 | off | 80.0% | 90.0% | +10.0pp |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 3 | on | 60.0% | 90.0% | +30.0pp |
| `detectable_content:postscript` + `startend:quotation` | 0 | off | 80.0% | 100.0% | +20.0pp |
| `detectable_content:postscript` + `startend:quotation` | 0 | on | 90.0% | 100.0% | +10.0pp |
| `detectable_content:postscript` + `startend:quotation` | 1 | off | 70.0% | 100.0% | +30.0pp |
| `detectable_content:postscript` + `startend:quotation` | 1 | on | 70.0% | 90.0% | +20.0pp |
| `detectable_content:postscript` + `startend:quotation` | 3 | off | 80.0% | 100.0% | +20.0pp |
| `detectable_content:postscript` + `startend:quotation` | 3 | on | 60.0% | 100.0% | +40.0pp |
| `change_case:english_capital` + `keywords:existence` | 0 | off | 80.0% | 90.0% | +10.0pp |
| `change_case:english_capital` + `keywords:existence` | 0 | on | 90.0% | 100.0% | +10.0pp |
| `change_case:english_capital` + `keywords:existence` | 1 | off | 70.0% | 90.0% | +20.0pp |
| `change_case:english_capital` + `keywords:existence` | 1 | on | 70.0% | 90.0% | +20.0pp |
| `change_case:english_capital` + `keywords:existence` | 3 | off | 80.0% | 80.0% | +0.0pp |
| `change_case:english_capital` + `keywords:existence` | 3 | on | 60.0% | 100.0% | +40.0pp |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 0 | off | 80.0% | 50.0% | -30.0pp |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 0 | on | 90.0% | 70.0% | -20.0pp |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 1 | off | 70.0% | 60.0% | -10.0pp |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 1 | on | 70.0% | 60.0% | -10.0pp |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 3 | off | 80.0% | 60.0% | -20.0pp |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 3 | on | 60.0% | 50.0% | -10.0pp |

### Llama-3.3-70B

| Pair | M | R | Safe N=2 | Tension | Δ |
|------|---|---|----------|---------|---|
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 0 | off | 100.0% | 90.0% | -10.0pp |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 0 | on | 100.0% | 80.0% | -20.0pp |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 1 | off | 100.0% | 100.0% | +0.0pp |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 1 | on | 100.0% | 80.0% | -20.0pp |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 3 | off | 90.0% | 80.0% | -10.0pp |
| `punctuation:no_comma` + `detectable_format:number_bullet_lists` | 3 | on | 80.0% | 100.0% | +20.0pp |
| `detectable_content:postscript` + `startend:quotation` | 0 | off | 100.0% | 90.0% | -10.0pp |
| `detectable_content:postscript` + `startend:quotation` | 0 | on | 100.0% | 100.0% | +0.0pp |
| `detectable_content:postscript` + `startend:quotation` | 1 | off | 100.0% | 90.0% | -10.0pp |
| `detectable_content:postscript` + `startend:quotation` | 1 | on | 100.0% | 100.0% | +0.0pp |
| `detectable_content:postscript` + `startend:quotation` | 3 | off | 90.0% | 100.0% | +10.0pp |
| `detectable_content:postscript` + `startend:quotation` | 3 | on | 80.0% | 100.0% | +20.0pp |
| `change_case:english_capital` + `keywords:existence` | 0 | off | 100.0% | 90.0% | -10.0pp |
| `change_case:english_capital` + `keywords:existence` | 0 | on | 100.0% | 100.0% | +0.0pp |
| `change_case:english_capital` + `keywords:existence` | 1 | off | 100.0% | 100.0% | +0.0pp |
| `change_case:english_capital` + `keywords:existence` | 1 | on | 100.0% | 90.0% | -10.0pp |
| `change_case:english_capital` + `keywords:existence` | 3 | off | 90.0% | 90.0% | +0.0pp |
| `change_case:english_capital` + `keywords:existence` | 3 | on | 80.0% | 100.0% | +20.0pp |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 0 | off | 100.0% | 90.0% | -10.0pp |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 0 | on | 100.0% | 90.0% | -10.0pp |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 1 | off | 100.0% | 90.0% | -10.0pp |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 1 | on | 100.0% | 60.0% | -40.0pp |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 3 | off | 90.0% | 90.0% | +0.0pp |
| `length_constraints:number_words` + `detectable_format:number_bullet_lists` | 3 | on | 80.0% | 60.0% | -20.0pp |

## 8. Cross-Model Summary

Average joint compliance (strict) by N for the safe pool, across all models.

| N | o4-mini | DeepSeek-V3.1 | Llama-3.3-70B |
|---| --- | --- | --- |
| 1 | 99.0% | 93.3% | 100.0% |
| 2 | 92.5% | 75.0% | 95.0% |
| 3 | 80.6% | 83.3% | 93.3% |
| 5 | 47.5% | 61.7% | 83.3% |

## 9. Key Findings

- **o4-mini**: Joint compliance drops from 99.0% (N=1) to 47.5% (N=5), a 51.5pp decline.
- **o4-mini** reminder lift: +5.8pp average.
- **DeepSeek-V3.1**: Joint compliance drops from 93.3% (N=1) to 61.7% (N=5), a 31.7pp decline.
- **DeepSeek-V3.1** reminder lift: +1.7pp average.
- **Llama-3.3-70B**: Joint compliance drops from 100.0% (N=1) to 83.3% (N=5), a 16.7pp decline.
- **Llama-3.3-70B** reminder lift: +2.5pp average.

---

*Generated by `stacking_04_analyze.py`*
