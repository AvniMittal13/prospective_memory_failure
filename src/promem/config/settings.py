"""Experiment-wide settings and configuration."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    """Immutable experiment-wide settings."""

    # -- Sampling --
    ifeval_per_type: int = 6
    num_ifeval_types: int = 15
    ifeval_total: int = 90  # 6 * 15
    benchmark_sample_size: int = 90
    gsm8k_triplets: int = 30
    gsm8k_quintuplets: int = 18
    cnndm_articles: int = 45
    cnndm_min_tokens: int = 600
    cnndm_max_tokens: int = 1000

    # -- Reproducibility --
    num_runs: int = 3
    run_seeds: tuple = (42, 137, 256)

    # -- API defaults --
    default_max_tokens: int = 2048
    default_temperature: float = 0.0
    max_concurrency: int = 10
    max_retries: int = 3
    retry_base_delay: float = 2.0
    retry_max_delay: float = 60.0

    # -- Paths (relative to project root) --
    output_dir: str = "outputs"
    stimuli_dir: str = "outputs/stimuli"
    responses_dir: str = "outputs/responses"
    evaluations_dir: str = "outputs/evaluations"
    analysis_dir: str = "outputs/analysis"

    def project_root(self) -> Path:
        """Return the project root (parent of src/)."""
        return Path(__file__).resolve().parents[3]

    def get_stimuli_path(self, run: int) -> Path:
        return self.project_root() / self.stimuli_dir / f"run_{run}"

    def get_responses_path(self, model_id: str) -> Path:
        return self.project_root() / self.responses_dir / model_id

    def get_evaluations_path(self, model_id: str) -> Path:
        return self.project_root() / self.evaluations_dir / model_id

    def get_analysis_path(self) -> Path:
        return self.project_root() / self.analysis_dir
