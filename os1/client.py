"""Python SDK for an OS1 server (os1.server): typed questions in, calibrated decisions out.

Only needs httpx; no torch, no model files. The request shape is the Jev-compatible
/v1/systemone, so the same client can point at any server that speaks it.

    from os1.client import OS1, YesNo, Choice, Score

    client = OS1("http://127.0.0.1:8000", api_key=None)
    res = client.decide(
        {"tool_name": "read_file", "parameters": {"path": "../../etc/passwd"}},
        {"unsafe": YesNo("Is this MCP tool call unsafe to execute?"),
         "kind": Choice("What kind of operation is this tool call?", ["read data", "write data", "other"])},
    )
    res["unsafe"].answer, res["unsafe"].p_yes, res["unsafe"].act   # "yes", 0.98, True

All questions in one call share a single pass over the state, so ask them together.
`act` comes from the server's calibration file: True = safe to act on automatically,
False = escalate to a human, None = this question has no calibration on the server.
"""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Mapping, Union

import httpx

State = Union[str, Mapping[str, Any]]


# ---------- questions ----------

@dataclass(frozen=True)
class YesNo:
    """A yes/no question. The answer carries P(yes)."""
    instructions: str

    def to_json(self) -> dict[str, Any]:
        return {"type": "noul", "instructions": self.instructions}


@dataclass(frozen=True)
class Choice:
    """Pick one option. Options are names, or a dict name -> description. With abstain=True the
    server also asks "does none of these options fit?" in the same pass; the answer's p_abstain
    holds P(none fits)."""
    instructions: str
    options: Union[list[str], tuple[str, ...], Mapping[str, str]]
    abstain: bool = False

    def to_json(self) -> dict[str, Any]:
        crit = dict(self.options) if isinstance(self.options, Mapping) else list(self.options)
        out = {"type": "choice", "instructions": self.instructions, "criteria": crit}
        if self.abstain:
            out["abstain"] = True
        return out


@dataclass(frozen=True)
class Score:
    """An ordered scale, lowest level first."""
    instructions: str
    levels: Union[list[str], tuple[str, ...]]

    def to_json(self) -> dict[str, Any]:
        return {"type": "score", "instructions": self.instructions, "criteria": list(self.levels)}


Question = Union[YesNo, Choice, Score]


# ---------- answers ----------

@dataclass
class Answer:
    type: str                         # "noul" | "choice" | "score"
    answer: str                       # "yes"/"no", the chosen option, or the most likely level
    probabilities: dict[str, float]   # calibrated when the server's calibration knows the question
    p_correct: float                  # probability that `answer` is right
    act: bool | None                  # True: act automatically; False: escalate; None: uncalibrated
    calibrated: bool
    confidence: float | None = None   # Jev-style confidence (choice / score)
    score: float | None = None        # score questions: expected level on a 0..1 scale
    p_abstain: float | None = None    # choice asked with abstain=True: P(none of the options fits)
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def p_yes(self) -> float:
        if self.type != "noul":
            raise AttributeError("p_yes is only defined for yes/no questions")
        return self.probabilities["yes"]

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "Answer":
        if d["type"] == "noul":
            p = float(d["noul"])
            return cls("noul", "yes" if p >= 0.5 else "no", {"no": 1 - p, "yes": p}, float(d["p_correct"]),
                       d.get("act"), bool(d.get("calibrated")), raw=dict(d))
        probs = {k: float(v) for k, v in d["probabilities"].items()}
        ans = d.get("choice") if d["type"] == "choice" else d.get("level")
        return cls(d["type"], ans, probs, float(d["p_correct"]), d.get("act"), bool(d.get("calibrated")),
                   confidence=d.get("confidence"), score=d.get("score"),
                   p_abstain=float(d["abstain"]) if d.get("abstain") is not None else None, raw=dict(d))


@dataclass
class Decision:
    answers: dict[str, Answer]
    model: str
    latency_ms: float
    usage: dict[str, Any]

    def __getitem__(self, qid: str) -> Answer:
        return self.answers[qid]

    def __iter__(self):
        return iter(self.answers)


class OS1Error(RuntimeError):
    def __init__(self, status: int, detail: Any) -> None:
        super().__init__(f"OS1 server returned {status}: {detail}")
        self.status, self.detail = status, detail


def _body(state: State, questions: Mapping[str, Question]) -> dict[str, Any]:
    if not questions:
        raise ValueError("ask at least one question")
    return {"state": state if isinstance(state, str) else dict(state),
            "questions": {qid: q.to_json() for qid, q in questions.items()}}


def _parse(r: httpx.Response) -> Decision:
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise OS1Error(r.status_code, detail)
    d = r.json()
    return Decision({qid: Answer.from_json(a) for qid, a in d["answers"].items()}, d.get("model", ""),
                    float(d.get("latency_ms", 0.0)), d.get("usage", {}))


def _retryable(e: Exception) -> bool:
    return isinstance(e, (httpx.TransportError,)) or (isinstance(e, OS1Error) and e.status >= 500)


# ---------- clients ----------

class OS1:
    """Synchronous client. Pass http_client to reuse a configured httpx.Client (or a test client)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", api_key: str | None = None, timeout: float = 30.0,
                 retries: int = 2, http_client: httpx.Client | None = None) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = http_client or httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout)
        self._headers, self.retries = headers, retries

    def decide(self, state: State, questions: Mapping[str, Question]) -> Decision:
        body = _body(state, questions)
        for attempt in range(self.retries + 1):
            try:
                return _parse(self._http.post("/v1/systemone", json=body, headers=self._headers))
            except Exception as e:  # noqa: BLE001 - retried only when transient
                if attempt == self.retries or not _retryable(e):
                    raise
                time.sleep(0.5 * 2 ** attempt)
        raise AssertionError("unreachable")

    def ask(self, state: State, question: Question) -> Answer:
        return self.decide(state, {"q": question})["q"]

    def decide_many(self, states: list[State], questions: Mapping[str, Question],
                    concurrency: int = 4) -> list[Decision]:
        """Same questions over many states, in input order. The server serialises model passes,
        so concurrency mainly hides network latency."""
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            return list(ex.map(lambda s: self.decide(s, questions), states))

    def health(self) -> dict[str, Any]:
        r = self._http.get("/health")
        if r.status_code >= 400:
            raise OS1Error(r.status_code, r.text)
        return r.json()

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "OS1":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class AsyncOS1:
    """Asynchronous client with the same methods (awaitable)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", api_key: str | None = None, timeout: float = 30.0,
                 retries: int = 2, http_client: httpx.AsyncClient | None = None) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = http_client or httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout)
        self._headers, self.retries = headers, retries

    async def decide(self, state: State, questions: Mapping[str, Question]) -> Decision:
        body = _body(state, questions)
        for attempt in range(self.retries + 1):
            try:
                return _parse(await self._http.post("/v1/systemone", json=body, headers=self._headers))
            except Exception as e:  # noqa: BLE001
                if attempt == self.retries or not _retryable(e):
                    raise
                await asyncio.sleep(0.5 * 2 ** attempt)
        raise AssertionError("unreachable")

    async def ask(self, state: State, question: Question) -> Answer:
        return (await self.decide(state, {"q": question}))["q"]

    async def decide_many(self, states: list[State], questions: Mapping[str, Question],
                          concurrency: int = 4) -> list[Decision]:
        sem = asyncio.Semaphore(max(1, concurrency))

        async def one(s: State) -> Decision:
            async with sem:
                return await self.decide(s, questions)

        return list(await asyncio.gather(*(one(s) for s in states)))

    async def aclose(self) -> None:
        await self._http.aclose()
