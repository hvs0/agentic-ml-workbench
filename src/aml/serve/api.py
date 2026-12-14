"""HTTP API. Services are built once on first use, from saved artifacts when present, otherwise from the bundled data.

Building is lazy rather than done in a lifespan hook, because serverless hosts do not
reliably run lifespan events. Nothing is written to disk here, so the read-only
filesystem of a serverless host is fine.
"""
from dataclasses import dataclass
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .. import config
from ..agent.policy import RulePolicy
from ..agent.runner import Agent
from ..agent.tools import build_tools
from ..data.ingest import load_chunks
from ..ml.intent import load_examples, load_model, predict, train
from ..retrieval.embedder import HashingEmbedder
from ..retrieval.index import VectorIndex


@dataclass
class Services:
    index: VectorIndex
    intent_model: object
    agent: Agent


@lru_cache(maxsize=1)
def get_services() -> Services:
    """Build the services once per process. Artifacts are written by scripts/build_artifacts.py, not here."""
    embedder = HashingEmbedder()
    if config.INDEX_PATH.exists():
        index = VectorIndex.load(embedder, config.INDEX_PATH)
    else:
        index = VectorIndex.build(embedder, load_chunks(config.DOCS_DIR))

    if config.INTENT_MODEL_PATH.exists():
        intent_model = load_model(config.INTENT_MODEL_PATH)
    else:
        texts, labels = load_examples(config.INTENT_CSV)
        intent_model, _ = train(texts, labels)

    agent = Agent(RulePolicy(), build_tools(index, intent_model), max_steps=config.AGENT_MAX_STEPS)
    return Services(index=index, intent_model=intent_model, agent=agent)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


class AskResponse(BaseModel):
    answer: str
    stopped_reason: str
    trace: list[dict[str, object]]


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)


class ClassifyResponse(BaseModel):
    label: str
    probability: float


app = FastAPI(
    title="Agentic ML Workbench",
    version="0.1.0",
    description="Retrieval, intent classification and a tool-using agent. Try POST /api/ask.",
)


@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {"service": "agentic-ml-workbench", "docs": "/docs", "health": "/api/health"}


@app.get("/api/health", tags=["ops"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/ask", response_model=AskResponse, tags=["agent"])
def ask(payload: AskRequest) -> AskResponse:
    result = get_services().agent.run(payload.question)
    trace = [{"tool": o.tool, "args": o.args, "output": o.output} for o in result.trace]
    return AskResponse(answer=result.answer, stopped_reason=result.stopped_reason, trace=trace)


@app.post("/api/classify", response_model=ClassifyResponse, tags=["ml"])
def classify(payload: ClassifyRequest) -> ClassifyResponse:
    label, probability = predict(get_services().intent_model, payload.text)
    return ClassifyResponse(label=label, probability=probability)
