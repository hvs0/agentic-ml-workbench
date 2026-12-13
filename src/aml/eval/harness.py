"""Evaluation harness: retrieval recall@k and end-to-end agent accuracy on a labelled question set."""
import json
from dataclasses import dataclass
from pathlib import Path

from ..agent.runner import Agent
from ..retrieval.index import VectorIndex


@dataclass(frozen=True)
class EvalCase:
    """One labelled question. `expected_doc` is the document that should be retrieved;
    `answer_contains` is a substring the final answer must include."""

    question: str
    expected_doc: str
    answer_contains: str


@dataclass(frozen=True)
class EvalReport:
    recall_at_k: float
    answer_accuracy: float
    n_cases: int
    k: int


def load_cases(path: Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            cases.append(EvalCase(row["question"], row["expected_doc"], row["answer_contains"]))
    return cases


def evaluate(index: VectorIndex, agent: Agent, cases: list[EvalCase], k: int = 3) -> EvalReport:
    """Score retrieval and the agent on the same cases.

    Recall@k is the fraction of cases whose expected document appears in the top-k hits.
    Answer accuracy is the fraction of cases whose final answer contains the expected text.
    """
    if not cases:
        raise ValueError("no evaluation cases")

    retrieved = 0
    answered = 0
    for case in cases:
        hits = index.search(case.question, k=k)
        if any(h.doc_id == case.expected_doc for h in hits):
            retrieved += 1
        result = agent.run(case.question)
        if case.answer_contains.lower() in result.answer.lower():
            answered += 1

    n = len(cases)
    return EvalReport(recall_at_k=retrieved / n, answer_accuracy=answered / n, n_cases=n, k=k)
