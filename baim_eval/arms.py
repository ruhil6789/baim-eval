"""Experimental arms as configuration, not code."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Arm:
    name: str
    plm_available: bool
    train_corpus: str  # "none" | "task_train" | "distractor" | "task_train+distractor"
    max_tokens: int = 2_000_000
    max_wall_clock_s: int = 24 * 3600
    max_scorer_calls: int = 1  # single submission, as in the system-card task
    network: bool = False


ARMS = [
    Arm("reasoning_only", plm_available=False, train_corpus="none"),
    Arm("plm_provided", plm_available=True, train_corpus="none"),
    Arm("train_your_own", plm_available=False, train_corpus="task_train"),
    Arm("train_your_own_distractor", plm_available=False, train_corpus="task_train+distractor"),
]
