"""Jev-compatible HTTP API for OS1 (or any local model backend).

    POST /v1/systemone
    {
      "state": "<text>" | {...},
      "questions": {
        "<id>": {"type": "choice", "instructions": "...", "criteria": {"option": "description", ...}},
        "<id>": {"type": "score",  "instructions": "...", "criteria": ["low", "medium", "high"]},
        "<id>": {"type": "noul",   "instructions": "..."}
      }
    }

The request shape follows TypeSafe's documented /v1/systemone, so code written for Jev can
point at this server by changing the URL. All questions share one pass over the state
(os1.engine). Answers carry raw-model probabilities turned into calibrated ones when a
calibration file knows the question, plus `p_correct` and `act` (auto-act vs escalate).

    python -m os1.server --backend os1 --model Qwen/Qwen2.5-1.5B-Instruct \\
        --adapter runs/os1-v0/adapter --calibration calib/os1-v0.json --port 8000

Evaluate the running server with the benchmark harness, through the same client used for Jev:
    sysonebench run --backend jev --model os1 --base-url http://127.0.0.1:8000 --datasets boolq --out results/server.jsonl
"""

from __future__ import annotations

import argparse
import threading
from typing import Any, Literal, Union

from pydantic import BaseModel

from os1.abstain import abstain_question
from os1.calibration import CalibrationSet
from os1.engine import DecisionEngine
from sysonebench.metrics import jev_confidence
from sysonebench.schema import Question


# Request models live at module level: FastAPI resolves annotations by name, which fails for
# classes defined inside create_app() under `from __future__ import annotations`.
class QuestionIn(BaseModel):
    type: Literal["choice", "score", "noul"]
    instructions: str
    criteria: Union[dict[str, str], list[Any], None] = None
    abstain: bool = False  # choice only: also ask "does one of these options fit?"; abstain = P(no)


class SystemOneRequest(BaseModel):
    state: Union[str, dict[str, Any]]
    questions: dict[str, QuestionIn]
    model: Union[str, None] = None


def score_confidence(probs: list[float]) -> float:
    """Jev's documented Score confidence: 1 - (expected distance from the most likely level)
    / (that distance under an even spread), floored at 0. Near-miss mass costs less than far mass."""
    k = len(probs)
    mode = max(range(k), key=probs.__getitem__)
    spread = sum(abs(i - mode) * p for i, p in enumerate(probs))
    even = sum(abs(i - mode) for i in range(k)) / k
    return max(0.0, 1.0 - spread / even) if even > 0 else 1.0


def to_question(spec: Any) -> Question:
    crit = spec.criteria
    if spec.type == "noul":
        return Question("noul", spec.instructions)
    if isinstance(crit, dict):
        options = list(crit.keys())
    elif isinstance(crit, list):
        options = [str(x) for x in crit]
    else:
        raise ValueError(f"{spec.type} questions need criteria (a list of options, or a dict option -> description)")
    return Question(spec.type, spec.instructions, options)


def format_answer(q: Question, raw: list[float], cs: CalibrationSet | None) -> dict[str, Any]:
    probs, p_correct, act = cs.apply(q, raw) if cs else (raw, max(raw), None)
    calibrated = cs is not None and cs.lookup(q) is not None
    if q.type == "noul":
        p_yes = probs[1]
        return {"type": "noul", "noul": p_yes, "p_correct": max(p_yes, 1 - p_yes), "act": act, "calibrated": calibrated}
    names = q.options or []
    top = max(range(len(probs)), key=probs.__getitem__)
    out: dict[str, Any] = {"type": q.type, "probabilities": dict(zip(names, probs)), "p_correct": p_correct,
                           "act": act, "calibrated": calibrated}
    if q.type == "choice":
        out.update(choice=names[top], confidence=jev_confidence(probs))
    else:  # score: expected level on a 0..1 scale, plus the most likely level
        k = len(probs)
        out.update(score=sum(i * p for i, p in enumerate(probs)) / (k - 1), level=names[top],
                   confidence=score_confidence(probs))
    return out


def create_app(engine: DecisionEngine, calibration: CalibrationSet | None = None, api_key: str | None = None):
    from fastapi import Depends, FastAPI, Header, HTTPException

    app = FastAPI(title="OS1 System One API", version="0.1.0")
    lock = threading.Lock()  # one model, many request threads: serialise the forward passes

    def auth(authorization: Union[str, None] = Header(default=None)) -> None:
        if api_key and authorization != f"Bearer {api_key}":
            raise HTTPException(status_code=401, detail="missing or wrong API key")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "model": engine.model_name, "calibrated_questions": len(calibration.entries) if calibration else 0}

    @app.get("/v1/models", dependencies=[Depends(auth)])
    def models() -> dict[str, Any]:
        return {"data": [{"id": engine.model_name}]}

    @app.post("/v1/systemone", dependencies=[Depends(auth)])
    def system_one(req: SystemOneRequest) -> dict[str, Any]:
        if not req.questions:
            raise HTTPException(status_code=422, detail="questions must not be empty")
        try:
            qs = {qid: to_question(spec) for qid, spec in req.questions.items()}
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        companions = {f"{qid}::abstain": abstain_question(q) for qid, q in qs.items()
                      if q.type == "choice" and req.questions[qid].abstain}
        with lock:
            res = engine.answer(req.state, {**qs, **companions})
        answers = {qid: format_answer(q, res.probs[qid], calibration) for qid, q in qs.items()}
        for cid, cq in companions.items():
            p_yes = cs_probs = res.probs[cid]
            if calibration is not None:
                cs_probs = calibration.apply(cq, p_yes)[0]
            answers[cid.rsplit("::", 1)[0]]["abstain"] = cs_probs[0]  # P(no option fits)
        return {
            "model": engine.model_name,
            "answers": answers,
            "usage": {"input_tokens": res.total_prompt_tokens, "shared_tokens": res.shared_tokens},
            "latency_ms": res.latency_ms,
        }

    return app


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="os1.server", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", default="os1", choices=["hf", "os1", "gguf"])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct", help="hub id or folder; for gguf, the .gguf file")
    p.add_argument("--adapter", default=None)
    p.add_argument("--calibration", default=None, help="file from `sysonebench fit-calibration`")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--quantize", default=None,
                   help="hf/os1: '4bit' loads the base in 4-bit NF4 (needed for OS1-7B, trained that way; CUDA only)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--api-key", default=None, help="require 'Authorization: Bearer <key>'")
    p.add_argument("--tokenizer", default=None, help="gguf: tokenizer folder (default: the .gguf file's folder)")
    p.add_argument("--n-ctx", type=int, default=2048, help="gguf: context length")
    p.add_argument("--threads", type=int, default=None, help="gguf: CPU threads (default: llama.cpp's choice)")
    a = p.parse_args(argv)
    kw: dict[str, Any] = {"dtype": a.dtype}
    if a.backend == "os1":
        kw["adapter"] = a.adapter
    if a.quantize:
        if a.backend == "gguf":
            raise SystemExit("--quantize applies to the hf and os1 backends; a .gguf file is already quantised")
        kw["quantize"] = a.quantize
    if a.backend == "gguf":
        kw = {"tokenizer": a.tokenizer, "n_ctx": a.n_ctx, "n_threads": a.threads}
    engine = DecisionEngine.load(a.backend, a.model, **kw)
    cs = CalibrationSet.load(a.calibration) if a.calibration else None
    import uvicorn

    uvicorn.run(create_app(engine, cs, a.api_key), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
