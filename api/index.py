"""Vercel entry point. Vercel looks for an ASGI `app` in api/index.py."""
import sys
from pathlib import Path

# Make the src/ layout importable inside the serverless bundle.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aml.serve.api import app  # noqa: E402,F401
