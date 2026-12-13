"""The agent loop: ask the policy for a step, run the tool, repeat until a final answer or the step limit."""
from dataclasses import dataclass, field

from .policy import Observation, Policy
from .tools import Tool


@dataclass
class AgentResult:
    """Final answer plus a full trace of tool calls, for debugging and evaluation."""

    answer: str
    trace: list[Observation] = field(default_factory=list)
    stopped_reason: str = "answered"


class Agent:
    def __init__(self, policy: Policy, tools: dict[str, Tool], max_steps: int = 4) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self.policy = policy
        self.tools = tools
        self.max_steps = max_steps

    def run(self, question: str) -> AgentResult:
        trace: list[Observation] = []
        tool_names = [f"{t.name}: {t.description}" for t in self.tools.values()]

        for _ in range(self.max_steps):
            step = self.policy.decide(question, trace, tool_names)
            if step.answer is not None:
                return AgentResult(answer=step.answer, trace=trace)

            if step.tool not in self.tools:
                # An unknown tool name is reported as an error observation so the policy can recover.
                trace.append(Observation(tool=str(step.tool), args=step.args, output="error: unknown tool"))
                continue

            output = self.tools[step.tool].run(step.args)
            trace.append(Observation(tool=step.tool, args=step.args, output=output))

        return AgentResult(
            answer="I could not reach an answer within the step limit.",
            trace=trace,
            stopped_reason="max_steps",
        )
