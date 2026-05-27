# Paper Improvements

## Writing-Only Fixes (no new experiments needed)

| # | Issue | Action |
|---|-------|--------|
| 5 | Reminder exceeds baseline — under-explored | Add paragraph in Discussion: the prompt restructuring is a *better format*, not just a recovery. Reframe "recovery" language throughout. |
| 6 | CNN/DM mislabeled as "cognitive load" | Call it "long-context" or "prompt-length" condition consistently. It's not load in the same sense as GSM8K. |
| 7 | Loose vs. strict never compared | Add 1-2 sentences in §5.1 comparing loose compliance to confirm findings aren't artifacts of strict checking. Data already exists. |
| 8 | Figure 3 appears in Discussion, referenced in §5.3 | Move fig:salience to appear near §5.3. Fix fig1 caption — panels labeled (a)/(b) but text references (b) then (a). |
| 9 | Tables 5+6 overlap | Merge Table 6 (gains) into Table 5 or drop it — gains are derivable from Table 5. |
| 10 | §5.5 mixes results and interpretation | Move non-monotonic scaling hypothesis and reasoning-model tradeoff speculation to Discussion. Keep §5.5 factual. |
| 11 | Conclusion is thin | Add forward-looking paragraph: implications for instruction-tuning research, prompt design standards, safety-critical deployments. |
| 12 | Missing related work on instruction robustness | Add paragraph citing instruction hierarchy, adversarial instruction-following, system-prompt adherence work. |
| 14 | No reproducibility statement | Add Reproducibility / Ethics section (ACL requirement). Mention code+data availability. |
| minor | `\down{}` readability, Table 4 abbrevs undefined, "first controlled evidence" hedge, 8154/8151 rounding | Small text fixes. |

## Experiment Improvements (new runs or analysis needed)

| # | Issue | What's needed | Effort |
|---|-------|---------------|--------|
| 1 | Confounded reminder (prefix + restructuring + reminder) | **Ablation**: run 3 new conditions per model: (a) original IFEval + task + reminder only (no prefix, no restructuring), (b) restructured prompt without reminder, (c) prefix-only. ~810 API calls each variant. | **High** — 2,430+ new API calls |
| 2 | "Cognitive load" ordering unvalidated | **Analysis** (no new runs): compute avg response length or token count per condition from existing data as a proxy for load. Or just soften the claim to "task complexity" in writing. | **Low** if writing fix; **Medium** if measuring proxy |
| 3 | Per-type n=6, low power | **Analysis**: compute bootstrap CIs on per-type rates from existing 3-run data. Add explicit caveat in §5.2. No new runs needed — just analysis + transparency. | **Low** |
| 4 | Baseline failures may overlap with load failures | **Analysis**: compute overlap — are items that fail at baseline the same ones failing under load? Jaccard similarity or conditional probability. Data already exists. | **Low** |
| 13 | No qualitative examples | **Extract** 2-3 illustrative failure cases from existing response data. Add to appendix. | **Low** |

## Priority Order

1. **Items 3, 4, 13** — low effort, high impact on reviewer satisfaction (analysis of existing data)
2. **Items 5, 6, 8, 9, 10, 11** — writing fixes, no data needed
3. **Item 2** — compute proxy metric from existing data, soften language
4. **Item 1** — the ablation is the single biggest gap; without it, soften "single reminder" claim throughout
