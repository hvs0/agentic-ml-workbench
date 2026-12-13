"""Intent classifier: TF-IDF features and logistic regression, trained with scikit-learn."""
import csv
from dataclasses import dataclass
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


@dataclass(frozen=True)
class TrainResult:
    """Outcome of one training run, kept for experiment tracking."""

    accuracy: float
    n_train: int
    n_test: int
    labels: list[str]


def load_examples(csv_path: Path) -> tuple[list[str], list[str]]:
    """Read a CSV with `text,label` columns."""
    texts: list[str] = []
    labels: list[str] = []
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            texts.append(row["text"].strip())
            labels.append(row["label"].strip())
    return texts, labels


def train(texts: list[str], labels: list[str], seed: int = 42) -> tuple[object, TrainResult]:
    """Fit the pipeline on a stratified 80/20 split and report held-out accuracy.

    The returned model is refit on all data, so the saved artifact uses every example.
    """
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=seed, stratify=labels
    )
    pipeline = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(max_iter=1000, random_state=seed),
    )
    pipeline.fit(x_train, y_train)
    accuracy = float(accuracy_score(y_test, pipeline.predict(x_test)))

    pipeline.fit(texts, labels)
    result = TrainResult(
        accuracy=accuracy,
        n_train=len(x_train),
        n_test=len(x_test),
        labels=sorted(set(labels)),
    )
    return pipeline, result


def save_model(model: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path) -> object:
    return joblib.load(path)


def predict(model: object, text: str) -> tuple[str, float]:
    """Return the predicted label and its probability."""
    probabilities = model.predict_proba([text])[0]  # type: ignore[attr-defined]
    best = int(probabilities.argmax())
    label = str(model.classes_[best])  # type: ignore[attr-defined]
    return label, float(probabilities[best])
