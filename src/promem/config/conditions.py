"""Experimental conditions and their specifications."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class Condition(str, Enum):
    C0 = "C0"  # IFEval baseline (original prompts)
    C1 = "C1"  # Task-only baseline (no IFEval constraint)
    C2 = "C2"  # IFEval + TriviaQA
    C3 = "C3"  # IFEval + MMLU
    C4_1 = "C4-1"  # IFEval + 1x GSM8K
    C4_3 = "C4-3"  # IFEval + 3x GSM8K
    C4_5 = "C4-5"  # IFEval + 5x GSM8K
    C5 = "C5"  # IFEval + CNN/DailyMail
    # V2: Natural embedding — original IFEval prompt + appended task
    C2_NAT = "C2-nat"  # IFEval original + TriviaQA
    C3_NAT = "C3-nat"  # IFEval original + MMLU
    C4_1_NAT = "C4-1-nat"  # IFEval original + 1x GSM8K
    C4_3_NAT = "C4-3-nat"  # IFEval original + 3x GSM8K
    C4_5_NAT = "C4-5-nat"  # IFEval original + 5x GSM8K
    C5_NAT = "C5-nat"  # IFEval original + CNN/DailyMail


@dataclass(frozen=True)
class ConditionSpec:
    """Specification for an experimental condition."""

    condition: Condition
    benchmark: Optional[str]  # None for C0; "triviaqa"/"mmlu"/"gsm8k"/"cnndm"
    has_ifeval: bool  # True for all except C1
    has_task: bool  # True for all except C0
    gsm8k_chain_length: int = 1  # 1/3/5 for C4 variants
    num_prompts_per_run: int = 90  # Varies by condition
    num_runs: int = 3  # C1 uses 1 run only
    natural: bool = False  # V2: use original IFEval prompt + appended task


CONDITION_SPECS: dict[Condition, ConditionSpec] = {
    Condition.C0: ConditionSpec(
        condition=Condition.C0,
        benchmark=None,
        has_ifeval=True,
        has_task=False,
        num_prompts_per_run=90,
    ),
    Condition.C1: ConditionSpec(
        condition=Condition.C1,
        benchmark="mixed",  # 90 TriviaQA + 90 MMLU + 90 GSM8K
        has_ifeval=False,
        has_task=True,
        num_prompts_per_run=270,
        num_runs=1,
    ),
    Condition.C2: ConditionSpec(
        condition=Condition.C2,
        benchmark="triviaqa",
        has_ifeval=True,
        has_task=True,
        num_prompts_per_run=90,
    ),
    Condition.C3: ConditionSpec(
        condition=Condition.C3,
        benchmark="mmlu",
        has_ifeval=True,
        has_task=True,
        num_prompts_per_run=90,
    ),
    Condition.C4_1: ConditionSpec(
        condition=Condition.C4_1,
        benchmark="gsm8k",
        has_ifeval=True,
        has_task=True,
        gsm8k_chain_length=1,
        num_prompts_per_run=90,
    ),
    Condition.C4_3: ConditionSpec(
        condition=Condition.C4_3,
        benchmark="gsm8k",
        has_ifeval=True,
        has_task=True,
        gsm8k_chain_length=3,
        num_prompts_per_run=30,
    ),
    Condition.C4_5: ConditionSpec(
        condition=Condition.C4_5,
        benchmark="gsm8k",
        has_ifeval=True,
        has_task=True,
        gsm8k_chain_length=5,
        num_prompts_per_run=18,
    ),
    Condition.C5: ConditionSpec(
        condition=Condition.C5,
        benchmark="cnndm",
        has_ifeval=True,
        has_task=True,
        num_prompts_per_run=45,
    ),
    # ── V2: Natural embedding conditions ──
    Condition.C2_NAT: ConditionSpec(
        condition=Condition.C2_NAT,
        benchmark="triviaqa",
        has_ifeval=True,
        has_task=True,
        num_prompts_per_run=90,
        natural=True,
    ),
    Condition.C3_NAT: ConditionSpec(
        condition=Condition.C3_NAT,
        benchmark="mmlu",
        has_ifeval=True,
        has_task=True,
        num_prompts_per_run=90,
        natural=True,
    ),
    Condition.C4_1_NAT: ConditionSpec(
        condition=Condition.C4_1_NAT,
        benchmark="gsm8k",
        has_ifeval=True,
        has_task=True,
        gsm8k_chain_length=1,
        num_prompts_per_run=90,
        natural=True,
    ),
    Condition.C4_3_NAT: ConditionSpec(
        condition=Condition.C4_3_NAT,
        benchmark="gsm8k",
        has_ifeval=True,
        has_task=True,
        gsm8k_chain_length=3,
        num_prompts_per_run=30,
        natural=True,
    ),
    Condition.C4_5_NAT: ConditionSpec(
        condition=Condition.C4_5_NAT,
        benchmark="gsm8k",
        has_ifeval=True,
        has_task=True,
        gsm8k_chain_length=5,
        num_prompts_per_run=18,
        natural=True,
    ),
    Condition.C5_NAT: ConditionSpec(
        condition=Condition.C5_NAT,
        benchmark="cnndm",
        has_ifeval=True,
        has_task=True,
        num_prompts_per_run=45,
        natural=True,
    ),
}
