"""Build the retrieval index and train the intent model, then log the run.

Run from the project root: python scripts/build_artifacts.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aml import config  # noqa: E402
from aml.data.ingest import load_chunks  # noqa: E402
from aml.ml.intent import load_examples, save_model, train  # noqa: E402
from aml.ml.tracking import log_run  # noqa: E402
from aml.retrieval.embedder import HashingEmbedder  # noqa: E402
from aml.retrieval.index import VectorIndex  # noqa: E402


def main() -> None:
    chunks = load_chunks(config.DOCS_DIR)
    index = VectorIndex.build(HashingEmbedder(), chunks)
    index.save(config.INDEX_PATH)
    print(f"index: {len(chunks)} chunks -> {config.INDEX_PATH}")

    texts, labels = load_examples(config.INTENT_CSV)
    model, result = train(texts, labels)
    save_model(model, config.INTENT_MODEL_PATH)
    print(f"intent model: accuracy={result.accuracy:.3f} -> {config.INTENT_MODEL_PATH}")

    run_path = log_run(
        config.RUNS_DIR,
        name="build-artifacts",
        params={"n_chunks": len(chunks), "n_examples": len(texts), "labels": result.labels},
        metrics={"intent_accuracy": result.accuracy, "n_train": result.n_train, "n_test": result.n_test},
    )
    print(f"run logged: {run_path}")


if __name__ == "__main__":
    main()
