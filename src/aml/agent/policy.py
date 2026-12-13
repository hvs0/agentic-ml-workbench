"""Decision policies: given the question and history, choose the next tool call or a final answer.

Two implementations are provided:
- `RulePolicy` is deterministic and works offline. It is the default and the one tests use.
- `ChatPolicy` asks an OpenAI-compatible chat model to pick the action as JSON.
"""
import json
import os
import re
from dataclasses import dataclass, field
from typing import Protocol

import httpx

# A run of digits, operators, parentheses and spaces, e.g. the "12 * (3 + 4)" in "what is 12 * (3 + 4)?".
_ARITHMETIC_RUN = re.compile(r"[\d\.\+\-\*/\(\)][\d\s\.\+\-\*/\(\)]*")


@dataclass
class Step:
    """One agent step: either a tool call, or a final answer."""

    tool: str | None = None
    args: dict[str, str] = field(default_factory=dict)
    answer: str | None = None


@dataclass
class Observation:
    """Result of an earlier tool call, fed back to the policy."""

    tool: str
    args: dict[str, str]
    output: str


class Policy(Protocol):
    def decide(self, question: str, history: list[Observation], tool_names: list[str]) -> Step: ...


class RulePolicy:
    """Routes arithmetic to the calculator and everything else to document search."""

    def decide(self, question: str, history: list[Observation], tool_names: list[str]) -> Step:
        if history:
            last = history[-1]
            if last.tool == "calculate":
                return Step(answer=f"The result is {last.output}.")
            if last.tool == "search_docs":
                # Answer with the best-matching passage, which is simple but easy to verify.
                first_passage = last.output.split("\n---\n")[0]
                passage = re.sub(r"^\[[^\]]+\]\s*", "", first_passage)
                return Step(answer=passage)
            return Step(answer=last.output)

        # Take the longest arithmetic-looking run that contains a digit and an operator.
        candidates = [
            run.strip()
            for run in _ARITHMETIC_RUN.findall(question)
            if any(ch.isdigit() for ch in run) and any(op in run for op in "+-*/")
        ]
        if candidates:
            expression = max(candidates, key=len).rstrip("?.!")
            return Step(tool="calculate", args={"expression": expression})
        return Step(tool="search_docs", args={"query": question})


class ChatPolicy:
    """Uses an OpenAI-compatible endpoint. Set AML_LLM_BASE_URL, AML_LLM_API_KEY and AML_LLM_MODEL."""

    SYSTEM = (
        "You are a tool-using assistant. Reply with JSON only. "
        'Either {"tool": "<name>", "args": {...}} to call a tool, or {"answer": "<text>"} to finish. '
        "Available tools:\n{tools}"
    )

    def __init__(self, base_url: str, api_key: str, model: str, client: httpx.Client | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.client = client or httpx.Client(timeout=30.0)

    @classmethod
    def from_env(cls) -> "ChatPolicy":
        return cls(
            base_url=os.environ["AML_LLM_BASE_URL"],
            api_key=os.environ["AML_LLM_API_KEY"],
            model=os.getenv("AML_LLM_MODEL", "gpt-4o-mini"),
        )

    def decide(self, question: str, history: list[Observation], tool_names: list[str]) -> Step:
        messages = [
            {"role": "system", "content": self.SYSTEM.format(tools="\n".join(tool_names))},
            {"role": "user", "content": question},
        ]
        for obs in history:
            messages.append({"role": "assistant", "content": json.dumps({"tool": obs.tool, "args": obs.args})})
            messages.append({"role": "user", "content": f"Tool output: {obs.output}"})

        response = self.client.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "messages": messages, "temperature": 0,
                  "response_format": {"type": "json_object"}},
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        data = json.loads(content)
        if "answer" in data:
            return Step(answer=str(data["answer"]))
        return Step(tool=str(data["tool"]), args={k: str(v) for k, v in data.get("args", {}).items()})
