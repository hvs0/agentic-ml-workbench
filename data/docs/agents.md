# Agents

An agent answers a question by choosing actions in a loop. At each step the policy looks at the question and the earlier observations, then either calls a tool or returns a final answer.

The tools in this workbench are search_docs, calculate and classify_intent. Each tool has a name and a short description, and the policy reads those descriptions when it decides what to call.

The calculator accepts only numbers with plus, minus, multiply and divide. It parses the expression into a syntax tree and evaluates only whitelisted nodes. It never calls eval, so arbitrary code cannot run.

Every run has a step limit. If the agent has not answered within that many tool calls, it stops and reports that the question could not be answered. A limit prevents runaway loops and bounds cost.

Every tool call is recorded in a trace. The trace makes each answer auditable and gives the evaluation harness a way to check what the agent did.
