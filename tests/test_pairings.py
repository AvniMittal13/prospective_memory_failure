"""Tests for sampling determinism and pairing logic."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from promem.data.pairings import create_pairings


MOCK_IFEVAL = [
    {"ifeval_key": f"if_{i}", "instruction_id": "test", "instruction_kwargs": {}}
    for i in range(90)
]

MOCK_BENCHMARK = [
    {"question": f"Q{i}", "gold_number": str(i)}
    for i in range(90)
]


class TestPairingDeterminism:
    def test_same_seed_same_result(self):
        p1 = create_pairings(MOCK_IFEVAL, MOCK_BENCHMARK, "C2", run_seed=42)
        p2 = create_pairings(MOCK_IFEVAL, MOCK_BENCHMARK, "C2", run_seed=42)
        # Check same IFEval keys paired with same benchmark items
        for a, b in zip(p1, p2):
            assert a["ifeval_sample"]["ifeval_key"] == b["ifeval_sample"]["ifeval_key"]
            assert len(a["benchmark_items"]) == len(b["benchmark_items"])

    def test_different_seed_different_result(self):
        p1 = create_pairings(MOCK_IFEVAL, MOCK_BENCHMARK, "C2", run_seed=42)
        p2 = create_pairings(MOCK_IFEVAL, MOCK_BENCHMARK, "C2", run_seed=137)
        # At least some pairings should differ
        diffs = sum(
            1 for a, b in zip(p1, p2)
            if a["benchmark_items"][0]["question"] != b["benchmark_items"][0]["question"]
        )
        assert diffs > 0

    def test_different_condition_decorrelates(self):
        p1 = create_pairings(MOCK_IFEVAL, MOCK_BENCHMARK, "C2", run_seed=42)
        p2 = create_pairings(MOCK_IFEVAL, MOCK_BENCHMARK, "C3", run_seed=42)
        # Different conditions with same seed should produce different pairings
        diffs = sum(
            1 for a, b in zip(p1, p2)
            if a["benchmark_items"][0]["question"] != b["benchmark_items"][0]["question"]
        )
        assert diffs > 0

    def test_chain_length(self):
        # Test triplet pairings
        mock_triplets = [[{"question": f"Q{i*3+j}"} for j in range(3)] for i in range(30)]
        p = create_pairings(
            MOCK_IFEVAL, mock_triplets, "C4-3", run_seed=42,
            chain_length=1, num_pairings=30,
        )
        assert len(p) == 30
