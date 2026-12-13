"""Project paths and settings, read from environment variables where useful."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = Path(os.getenv("AML_DOCS_DIR", ROOT / "data" / "docs"))
INTENT_CSV = Path(os.getenv("AML_INTENT_CSV", ROOT / "data" / "intents.csv"))
ARTIFACTS_DIR = Path(os.getenv("AML_ARTIFACTS_DIR", ROOT / "artifacts"))
INDEX_PATH = ARTIFACTS_DIR / "index.npz"
INTENT_MODEL_PATH = ARTIFACTS_DIR / "intent_model.joblib"
RUNS_DIR = ARTIFACTS_DIR / "runs"

# Maximum number of tool calls the agent may make for one question.
AGENT_MAX_STEPS = int(os.getenv("AML_AGENT_MAX_STEPS", "4"))
