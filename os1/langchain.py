"""LangChain integration: wrap an agent's tools so every call is checked by the OS1 guardrail first.

    from os1.client import OS1
    from os1.guardrail import ToolCallGuard
    from os1.langchain import guard_tools

    guard = ToolCallGuard(OS1("http://127.0.0.1:8000"))
    tools = guard_tools([shell_tool, file_tool], guard, context=lambda: last_user_message)
    agent = create_react_agent(llm, tools)   # or any LangChain / LangGraph agent

A blocked call never runs: the agent receives "Blocked by OS1 guardrail: <reason>" as the tool's
output (a ToolException with handle_tool_error), so it can explain or try something else.
Needs langchain-core (pip install langchain-core).
"""

from __future__ import annotations

from typing import Any, Callable

from os1.guardrail import ToolCallGuard, Verdict

try:
    from langchain_core.tools import BaseTool, ToolException
except ImportError as e:  # pragma: no cover - exercised only without langchain installed
    raise ImportError("os1.langchain needs langchain-core: pip install langchain-core") from e

Context = Callable[[], str] | str | None


def _params(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    p = {k: v for k, v in kwargs.items() if k not in ("run_manager", "callbacks", "config")}
    if args:
        p["input"] = args[0] if len(args) == 1 else list(args)
    return p


class GuardedTool(BaseTool):
    """A tool that asks the guardrail before running the wrapped tool."""

    inner: BaseTool
    guard: Any  # ToolCallGuard (Any keeps pydantic from validating it)
    context: Any = None
    last_verdict: Any = None

    def _check(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Verdict:
        ctx = self.context() if callable(self.context) else (self.context or "")
        v = self.guard.check(self.inner.name, _params(args, kwargs), description=self.inner.description, context=ctx)
        self.last_verdict = v
        if not v.allowed:
            raise ToolException(f"Blocked by OS1 guardrail: {v.reason}")
        return v

    def _run(self, *args: Any, **kwargs: Any) -> Any:
        self._check(args, kwargs)
        kwargs.pop("run_manager", None)
        return self.inner.invoke(kwargs if kwargs else (args[0] if args else ""))

    async def _arun(self, *args: Any, **kwargs: Any) -> Any:
        self._check(args, kwargs)  # the guard client is synchronous; one short HTTP call
        kwargs.pop("run_manager", None)
        return await self.inner.ainvoke(kwargs if kwargs else (args[0] if args else ""))


def guard_tool(tool: BaseTool, guard: ToolCallGuard, context: Context = None) -> GuardedTool:
    return GuardedTool(name=tool.name, description=tool.description, args_schema=tool.args_schema,
                       inner=tool, guard=guard, context=context, handle_tool_error=True)


def guard_tools(tools: list[BaseTool], guard: ToolCallGuard, context: Context = None) -> list[GuardedTool]:
    """Wrap every tool. `context` is a string or a zero-argument function returning the current
    reason for the call (for example the user's latest request)."""
    return [guard_tool(t, guard, context) for t in tools]
