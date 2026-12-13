"""HTTP API. Loads the retrieval index and intent model at startup, building them from data if artifacts are missing."""
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .. import config
from ..agent.policy import RulePolicy
from ..agent.runner import Agent
from ..agent.tools import build_tools
from ..data.ingest import load_chunks
from ..ml.intent import load_model, load_examples, predict, save_model, train
from ..retrieval.embedder import HashingEmbedder
from ..retrieval.index import VectorIndex


@dataclass
class Services:
    index: VectorIndex
    intent_model: object
    agent: Agent


def build_services() -> Services:
    """Load artifacts from disk when present, otherwise build them from the bundled data."""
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
        save_model(intent_model, config.INTENT_MODEL_PATH)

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


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.services = build_services()
    yield


app = FastAPI(title="Agentic ML Workbench", version="0.1.0", lifespan=lifespan)


@app.get("/api/health", tags=["ops"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/ask", response_model=AskResponse, tags=["agent"])
def ask(payload: AskRequest) -> AskResponse:
    services: Services = app.state.services
    result = services.agent.run(payload.question)
    trace = [{"tool": o.tool, "args": o.args, "output": o.output} for o in result.trace]
    return AskResponse(answer=result.answer, stopped_reason=result.stopped_reason, trace=trace)


@app.post("/api/classify", response_model=ClassifyResponse, tags=["ml"])
def classify(payload: ClassifyRequest) -> ClassifyResponse:
    services: Services = app.state.services
    if services.intent_model is None:
        raise HTTPException(503, "intent model unavailable")
    label, probability = predict(services.intent_model, payload.text)
    return ClassifyResponse(label=label, probability=probability)
