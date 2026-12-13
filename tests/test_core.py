"""Unit tests for chunking, embeddings, index search, the calculator and the agent loop."""
from pathlib import Path

import numpy as np
import pytest

from aml.agent.policy import Observation, RulePolicy, Step
from aml.agent.runner import Agent
from aml.agent.tools import Tool, safe_eval_arithmetic
from aml.data.ingest import Chunk, split_into_chunks
from aml.retrieval.embedder import HashingEmbedder
from aml.retrieval.index import VectorIndex


def test_split_groups_paragraphs_under_limit() -> None:
    text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
    chunks = split_into_chunks(text, max_chars=40)
    assert chunks == ["First paragraph.\n\nSecond paragraph.", "Third paragraph."]


def test_split_keeps_long_paragraph_whole() -> None:
    long = "x" * 900
    assert split_into_chunks(long, max_chars=100) == [long]


def test_embedder_is_deterministic_and_unit_length() -> None:
    embedder = HashingEmbedder(dim=128)
    a = embedder.embed(["vector search with cosine similarity"])
    b = embedder.embed(["vector search with cosine similarity"])
    assert np.allclose(a, b)
    assert np.isclose(np.linalg.norm(a[0]), 1.0, atol=1e-5)


def test_index_returns_most_similar_chunk_first() -> None:
    chunks = [
        Chunk("deploy", "docker container deployment and rollout"),
        Chunk("ml", "logistic regression classifier training metrics"),
    ]
    index = VectorIndex.build(HashingEmbedder(), chunks)
    hits = index.search("train a classifier", k=2)
    assert hits[0].doc_id == "ml"
    assert hits[0].score >= hits[1].score


def test_index_round_trips_through_disk(tmp_path: Path) -> None:
    chunks = [Chunk("a", "alpha beta"), Chunk("b", "gamma delta")]
    index = VectorIndex.build(HashingEmbedder(), chunks)
    path = tmp_path / "index.npz"
    index.save(path)
    loaded = VectorIndex.load(HashingEmbedder(), path)
    assert [c.doc_id for c in loaded.chunks] == ["a", "b"]
    assert np.allclose(loaded.vectors, index.vectors)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [("1 + 2 * 3", 7.0), ("(10 - 4) / 3", 2.0), ("-5 + 2", -3.0)],
)
def test_calculator_evaluates_arithmetic(expression: str, expected: float) -> None:
    assert safe_eval_arithmetic(expression) == expected


@pytest.mark.parametrize("expression", ["__import__('os')", "open('x')", "2 ** 3", "a + 1"])
def test_calculator_rejects_unsafe_or_unsupported_input(expression: str) -> None:
    with pytest.raises((ValueError, SyntaxError)):
        safe_eval_arithmetic(expression)


def test_rule_policy_routes_arithmetic_to_calculator() -> None:
    step = RulePolicy().decide("what is 12 * 4", [], ["calculate"])
    assert step.tool == "calculate"
    assert step.args["expression"] == "12 * 4"


def test_rule_policy_sends_plain_questions_to_search() -> None:
    step = RulePolicy().decide("How do I roll out a new version?", [], ["search_docs"])
    assert step.tool == "search_docs"


def test_agent_stops_at_step_limit() -> None:
    class LoopingPolicy:
        def decide(self, question: str, history: list[Observation], tool_names: list[str]) -> Step:
            return Step(tool="echo", args={"text": "again"})

    echo = Tool("echo", "repeats its input", lambda args: args["text"])
    result = Agent(LoopingPolicy(), {"echo": echo}, max_steps=3).run("anything")
    assert result.stopped_reason == "max_steps"
    assert len(result.trace) == 3


def test_agent_recovers_from_unknown_tool() -> None:
    class OnceBadPolicy:
        def __init__(self) -> None:
            self.calls = 0

        def decide(self, question: str, history: list[Observation], tool_names: list[str]) -> Step:
            self.calls += 1
            if self.calls == 1:
                return Step(tool="missing", args={})
            return Step(answer="recovered")

    result = Agent(OnceBadPolicy(), {}, max_steps=4).run("q")
    assert result.answer == "recovered"
    assert result.trace[0].output == "error: unknown tool"


def test_agent_rejects_zero_steps() -> None:
    with pytest.raises(ValueError):
        Agent(RulePolicy(), {}, max_steps=0)
