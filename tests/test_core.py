import json
import math

import httpx
import numpy as np
import pytest

from sysonebench import metrics as M
from sysonebench.backends import JevBackend, OpenAICompatBackend, UniformBackend
from sysonebench.datasets import SPECS, convert_rows
from sysonebench.prompts import letter_prompt
from sysonebench.report import summarize
from sysonebench.runner import run
from sysonebench.schema import Item, Question, load_items, write_jsonl

# ---------- schema ----------

def test_question_validation():
    with pytest.raises(ValueError):
        Question("choice", "pick", ["a"])
    with pytest.raises(ValueError):
        Question("noul", "yes?", ["a", "b"])
    with pytest.raises(ValueError):
        Item("x", "d", "s", Question("choice", "q", ["a", "b"]), label=2)


def test_item_roundtrip(tmp_path):
    it = Item("x", "d", {"k": 1}, Question("score", "q", ["lo", "mid", "hi"]), 2)
    write_jsonl(tmp_path / "a.jsonl", [it.to_dict()])
    assert load_items(tmp_path / "a.jsonl")[0] == it


# ---------- converters (fixtures mimic HF rows) ----------

def test_converters():
    cases = {
        "boolq": ([{"question": "is the sky blue", "answer": True, "passage": "The sky is blue."}], []),
        "mnli": ([{"premise": "A", "hypothesis": "B", "label": 2}, {"premise": "A", "hypothesis": "B", "label": -1}],
                 ["entailment", "neutral", "contradiction"]),
        "ag_news": ([{"text": "Team wins", "label": 1}], ["World", "Sports", "Business", "Sci/Tech"]),
        "banking77": ([{"text": "card lost", "label": 1}], ["activate_my_card", "lost_or_stolen_card"]),
        "clinc150": ([{"text": "hi there", "intent": 1}], ["balance", "oos"]),
        "yelp": ([{"text": "great", "label": 4}], ["1 star", "2 stars", "3 stars", "4 stars", "5 stars"]),
    }
    for name, (rows, names) in cases.items():
        items = convert_rows(SPECS[name], rows, names)
        assert items, name
        assert items[0].dataset == name
    assert len(convert_rows(SPECS["mnli"], cases["mnli"][0], cases["mnli"][1])) == 1  # unlabeled dropped
    b = convert_rows(SPECS["banking77"], *cases["banking77"])[0]
    assert b.question.options == ["activate my card", "lost or stolen card"]
    c = convert_rows(SPECS["clinc150"], *cases["clinc150"])[0]
    assert c.question.options[c.label].startswith("out of scope")
    y = convert_rows(SPECS["yelp"], *cases["yelp"])[0]
    assert y.question.type == "score" and y.label == 4


# ---------- metrics ----------

def test_ece_perfect_and_bad():
    assert M.ece([1, 1, 1], [1, 1, 1]) == 0
    assert math.isclose(M.ece([0.9] * 10, [1] * 5 + [0] * 5), 0.4)


def test_brier_rps_nll():
    assert M.brier_multiclass([[1, 0, 0]], [0]) == 0
    assert math.isclose(M.brier_multiclass([[0, 1, 0]], [0]), 2.0)
    assert math.isclose(M.brier_binary([0.7], [1]), 0.09)
    near = M.rps([[0, 1, 0, 0, 0]], [0])
    far = M.rps([[0, 0, 0, 0, 1]], [0])
    assert near < far
    assert math.isclose(M.nll([[0.5, 0.5]], [0]), math.log(2))


def test_aurc_rewards_good_ranking():
    correct = [1, 1, 0, 0]
    good = M.aurc([0.9, 0.8, 0.3, 0.2], correct)
    bad = M.aurc([0.2, 0.3, 0.8, 0.9], correct)
    tied = M.aurc([0.5] * 4, correct)
    assert good < bad
    assert math.isclose(tied, bad)  # ties break pessimistically, so no free credit
    assert math.isclose(good, (0 + 0 + 1 / 3 + 2 / 4) / 4)


def test_jev_confidence_matches_docs():
    # docs: confidence 0.5 = top prob 0.75 with two options, 0.55 with ten
    assert math.isclose(M.jev_confidence([0.75, 0.25]), 0.5)
    assert math.isclose(M.jev_confidence([0.55] + [0.05] * 9), 0.5)


def test_macro_f1_and_flip():
    assert M.macro_f1([0, 1, 1], [0, 1, 1]) == 1.0
    assert M.flip_rate([0, 1, 2, 3], [0, 1, 2, 0]) == 0.25


# ---------- backends with mocked HTTP ----------

def _item_choice():
    return Item("t1", "demo", "Team wins the cup", Question("choice", "Topic?", ["World", "Sports", "Business"]), 1)


def test_openai_backend_reads_logprobs():
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        assert body["max_tokens"] == 1 and body["logprobs"] is True
        top = [{"token": "B", "logprob": math.log(0.7)}, {"token": " A", "logprob": math.log(0.2)},
               {"token": "Sports", "logprob": math.log(0.05)}]
        return httpx.Response(200, json={"choices": [{"logprobs": {"content": [{"token": "B", "top_logprobs": top}]}}]})

    be = OpenAICompatBackend("m", base_url="http://x/v1", api_key="k",
                             client=httpx.Client(transport=httpx.MockTransport(handler)))
    probs, approx = be.predict(_item_choice())
    assert not approx
    assert np.allclose(probs, [0.2 / 0.9, 0.7 / 0.9, 0.0])


def test_openai_backend_refuses_huge_choice():
    it = Item("t", "d", "s", Question("choice", "q", [f"o{i}" for i in range(30)]), 0)
    be = OpenAICompatBackend("m", base_url="http://x/v1", client=httpx.Client(transport=httpx.MockTransport(lambda r: None)))
    with pytest.raises(ValueError):
        be.predict(it)


def test_jev_backend_parses_choice_and_noul():
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        q = body["questions"]["q"]
        if q["type"] == "noul":
            return httpx.Response(200, json={"answers": {"q": {"type": "noul", "noul": 0.8}}})
        assert set(q["criteria"]) == {"World", "Sports", "Business"}
        return httpx.Response(200, json={"answers": {"q": {"type": "choice", "choice": "Sports", "confidence": 0.7,
                                         "probabilities": {"World": 0.1, "Sports": 0.8, "Business": 0.1}}}})

    be = JevBackend(api_key="k", client=httpx.Client(transport=httpx.MockTransport(handler)))
    probs, _ = be.predict(_item_choice())
    assert np.allclose(probs, [0.1, 0.8, 0.1])
    probs, _ = be.predict(Item("n", "d", "s", Question("noul", "urgent?"), 1))
    assert np.allclose(probs, [0.2, 0.8])


# ---------- runner + report end to end ----------

def test_run_resume_and_report(tmp_path):
    items = convert_rows(SPECS["ag_news"], [{"text": f"t{i}", "label": i % 4} for i in range(8)],
                         ["World", "Sports", "Business", "Sci/Tech"])
    out = tmp_path / "preds.jsonl"
    n1 = run(UniformBackend(), items, out, repeats=2)
    n2 = run(UniformBackend(), items, out, repeats=2)  # resume: nothing left to do
    assert (n1, n2) == (16, 0)
    rows = summarize([out])
    assert len(rows) == 1
    r = rows[0]
    assert r["n_items"] == 8 and r["runs"] == 2 and r["errors"] == 0
    assert math.isclose(r["acc"], 0.25)  # argmax of uniform = option 0
    assert r["flip_rate"] == 0.0


def test_runner_records_errors(tmp_path):
    class Boom:
        name, model = "boom", "x"

        def predict(self, item):
            raise RuntimeError("nope")

    out = tmp_path / "p.jsonl"
    run(Boom(), [_item_choice()], out, repeats=1)
    rows = summarize([out])
    assert rows[0]["errors"] == 1


def test_letter_prompt():
    prompt, toks = letter_prompt(_item_choice())
    assert "B. Sports" in prompt and toks == ["A", "B", "C"]


def test_msmarco_converter_balanced_and_skips_missing():
    spec = SPECS["msmarco"]
    row = {"query": "what is rust", "passages": {"is_selected": [0, 1, 0], "passage_text": ["a", "b", "c"]}}
    pos = spec.convert(dict(row, _row=0), [])
    neg = spec.convert(dict(row, _row=1), [])
    assert pos[2] == 1 and pos[0]["passage"] == "b"
    assert neg[2] == 0 and neg[0]["passage"] in ("a", "c")
    assert spec.convert({"query": "q", "passages": {"is_selected": [0], "passage_text": ["x"]}, "_row": 2}, []) is None
    assert pos[1].type == "noul"
    clean = spec.convert(dict(row, _row=1, _other_passage="passage about another query"), [])
    assert clean[2] == 0 and clean[0]["passage"] == "passage about another query"


def test_report_and_calibrate_split_mixed_question_types(tmp_path):
    from sysonebench.calibrate import calibration_table
    from sysonebench.schema import Prediction

    rng = np.random.default_rng(0)
    preds = []
    for i in range(60):
        p = float(rng.uniform(0.05, 0.95))
        preds.append(Prediction(f"n{i}", "tasks", "noul", int(rng.uniform() < p), "hf", "m", 0, [1 - p, p], 1.0).to_dict())
        q = rng.dirichlet(np.ones(4)).tolist()
        preds.append(Prediction(f"c{i}", "tasks", "choice", int(rng.integers(4)), "hf", "m", 0, q, 1.0).to_dict())
        s = rng.dirichlet(np.ones(5)).tolist()
        preds.append(Prediction(f"s{i}", "tasks", "score", int(rng.integers(5)), "hf", "m", 0, s, 1.0).to_dict())
    write_jsonl(tmp_path / "p.jsonl", preds)
    rows = summarize([tmp_path / "p.jsonl"])
    assert {r["dataset"] for r in rows} == {"tasks:noul", "tasks:choice", "tasks:score"}
    assert all(r["brier"] <= 2.0 for r in rows)
    assert next(r for r in rows if r["dataset"] == "tasks:noul")["brier"] <= 1.0
    cal = calibration_table([tmp_path / "p.jsonl"])  # used to crash on mixed option counts
    assert {r["dataset"] for r in cal} == {"tasks:noul/2", "tasks:choice/4", "tasks:score/5"}
