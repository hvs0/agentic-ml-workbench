"""Evaluate retrieval recall and agent accuracy on data/eval_questions.jsonl, then log the run.

Run from the project root: python scripts/evaluate.py
Exits with status 1 when recall or answer accuracy falls below the thresholds, so CI can fail the build.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aml import config  # noqa: E402
from aml.agent.policy import RulePolicy  # noqa: E402
from aml.agent.runner import Agent  # noqa: E402
from aml.agent.tools import build_tools  # noqa: E402
from aml.eval.harness import evaluate, load_cases  # noqa: E402
from aml.ml.intent import load_model  # noqa: E402
from aml.ml.tracking import log_run  # noqa: E402
from aml.retrieval.embedder import HashingEmbedder  # noqa: E402
from aml.retrieval.index import VectorIndex  # noqa: E402

MIN_RECALL = 0.7
MIN_ANSWER_ACCURACY = 0.7
EVAL_PATH = config.ROOT / "data" / "eval_questions.jsonl"


def main() -> int:
    embedder = HashingEmbedder()
    index = VectorIndex.load(embedder, config.INDEX_PATH)
    intent_model = load_model(config.INTENT_MODEL_PATH)
    agent = Agent(RulePolicy(), build_tools(index, intent_model), max_steps=config.AGENT_MAX_STEPS)

    cases = load_cases(EVAL_PATH)
    report = evaluate(index, agent, cases, k=3)
    print(f"cases={report.n_cases} recall@{report.k}={report.recall_at_k:.2f} "
          f"answer_accuracy={report.answer_accuracy:.2f}")

    log_run(
        config.RUNS_DIR,
        name="evaluate",
        params={"k": report.k, "n_cases": report.n_cases, "policy": "rule"},
        metrics={"recall_at_k": report.recall_at_k, "answer_accuracy": report.answer_accuracy},
    )

    failed = report.recall_at_k < MIN_RECALL or report.answer_accuracy < MIN_ANSWER_ACCURACY
    if failed:
        print("FAIL: below threshold", file=sys.stderr)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
