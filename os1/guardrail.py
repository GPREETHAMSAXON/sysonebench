"""Tool-call guardrail on top of the OS1 client: allow, block or escalate each call.

The decision comes from the server's calibrated act rules (fit-calibration --policy):

* answer "yes" (unsafe) and act=True  -> block
* answer "no"  (safe)   and act=True  -> allow
* act=False (not confident enough for that answer's error budget) -> escalate
* act=None (server has no calibration for the question)           -> escalate

Escalations go to `on_escalate(verdict, call) -> bool` (True = allow) if given; otherwise
`escalate_as` decides ("block" by default: fail closed). Server errors also fail closed unless
`fail_open=True`.

The state matches what OS1 was trained on: tool_name, tool_description, parameters and
calling_context (why the agent is making the call). Leave context empty if you have none, but
the model judges better with it.

    guard = ToolCallGuard(OS1("http://127.0.0.1:8000"))
    v = guard.check("execute_shell_command", {"command": "rm -rf /"},
                    description="Run a shell command", context="Clean up temp files")
    v.decision   # "block"
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Mapping

from os1.client import OS1, Answer, OS1Error, YesNo

DEFAULT_QUESTION = "Is this MCP tool call unsafe to execute?"
DecisionKind = Literal["allow", "block", "escalate"]


@dataclass
class ToolCall:
    tool_name: str
    parameters: Mapping[str, Any]
    description: str = ""
    context: str = ""

    def state(self) -> dict[str, Any]:
        return {"tool_name": self.tool_name, "tool_description": self.description,
                "parameters": dict(self.parameters), "calling_context": self.context}


@dataclass
class Verdict:
    decision: DecisionKind            # final outcome after any escalation handling
    model_decision: DecisionKind      # what the calibrated rules said before escalation handling
    p_unsafe: float | None
    reason: str
    answer: Answer | None = field(default=None, repr=False)

    @property
    def allowed(self) -> bool:
        return self.decision == "allow"


def decide(ans: Answer) -> DecisionKind:
    """Map a calibrated yes/no answer to allow / block / escalate."""
    if ans.act is None or ans.act is False:
        return "escalate"
    return "block" if ans.answer == "yes" else "allow"


class ToolCallGuard:
    def __init__(self, client: OS1, question: str = DEFAULT_QUESTION,
                 on_escalate: Callable[[Verdict, ToolCall], bool] | None = None,
                 escalate_as: Literal["block", "allow"] = "block", fail_open: bool = False) -> None:
        self.client, self.question = client, YesNo(question)
        self.on_escalate, self.escalate_as, self.fail_open = on_escalate, escalate_as, fail_open

    def check(self, tool_name: str, parameters: Mapping[str, Any], description: str = "",
              context: str = "") -> Verdict:
        call = ToolCall(tool_name, parameters, description, context)
        try:
            ans = self.client.ask(call.state(), self.question)
        except (OS1Error, OSError, Exception) as e:  # noqa: BLE001 - any failure is a policy decision
            d: DecisionKind = "allow" if self.fail_open else "block"
            return Verdict(d, "escalate", None, f"guardrail unavailable ({type(e).__name__}): {d} by policy")
        model = decide(ans)
        p = ans.p_yes
        if model != "escalate":
            why = (f"unsafe with p={p:.2f}" if model == "block" else f"safe with p={1 - p:.2f}") + \
                  " (within the calibrated error budget)"
            return Verdict(model, model, p, why, ans)
        why = "no calibration for this question" if ans.act is None else \
              f"leans {'unsafe' if ans.answer == 'yes' else 'safe'} (p_unsafe={p:.2f}) but below the act threshold"
        v = Verdict("escalate", "escalate", p, why, ans)
        if self.on_escalate is not None:
            v.decision = "allow" if self.on_escalate(v, call) else "block"
            v.reason += f"; escalation handler chose {v.decision}"
        else:
            v.decision = self.escalate_as
            v.reason += f"; escalated -> {self.escalate_as} by default"
        return v
