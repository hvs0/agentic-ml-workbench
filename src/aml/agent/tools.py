"""Tools the agent can call. Each tool takes a dict of arguments and returns a string."""
import ast
import operator
from collections.abc import Callable
from dataclasses import dataclass

from ..ml.intent import predict as predict_intent
from ..retrieval.index import VectorIndex

_BIN_OPS: dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_MAX_EXPR_LEN = 100


def safe_eval_arithmetic(expression: str) -> float:
    """Evaluate +, -, *, / on numbers without calling `eval`.

    The expression is parsed into an AST and only whitelisted node types are
    evaluated, so arbitrary code cannot run.
    """
    if len(expression) > _MAX_EXPR_LEN:
        raise ValueError("expression too long")

    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            return _BIN_OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -walk(node.operand)
        raise ValueError("unsupported expression")

    tree = ast.parse(expression.strip(), mode="eval")
    return walk(tree)


@dataclass
class Tool:
    """A named capability with a description the policy reads when choosing tools."""

    name: str
    description: str
    run: Callable[[dict[str, str]], str]


def build_tools(index: VectorIndex, intent_model: object) -> dict[str, Tool]:
    """Create the tool registry used by the agent."""

    def search_docs(args: dict[str, str]) -> str:
        hits = index.search(args.get("query", ""), k=3)
        if not hits:
            return "no documents found"
        return "\n---\n".join(f"[{h.doc_id}] {h.text}" for h in hits)

    def calculate(args: dict[str, str]) -> str:
        try:
            return str(safe_eval_arithmetic(args.get("expression", "")))
        except (ValueError, SyntaxError, ZeroDivisionError) as exc:
            return f"error: {exc}"

    def classify_intent(args: dict[str, str]) -> str:
        label, probability = predict_intent(intent_model, args.get("text", ""))
        return f"{label} ({probability:.2f})"

    tools = [
        Tool("search_docs", "Search the document collection. Args: query", search_docs),
        Tool("calculate", "Evaluate arithmetic. Args: expression", calculate),
        Tool("classify_intent", "Classify the intent of a user message. Args: text", classify_intent),
    ]
    return {t.name: t for t in tools}
