"""Compute path: candidates are extracted by code, roles picked by the model, the result computed by code.
An oracle model that always picks the right operand must get every stress item right."""
import datetime as dt

import pytest

from os1.compute import (Compare, Count, Date, DaysBetween, Number, SumProduct, answer_compute, evaluate,
                         expr_for_stress, extract_candidates, parse_number, records_of, to_distribution)
from os1.engine import EngineResult
from sysonebench.schema import Question
from sysonebench.stress import build_compute


class Oracle:
    """Answers each role question with the option whose value is the right one, and each per-record yes/no
    question with a rule, the way a perfect model would."""

    def __init__(self, truth: dict, record_rule=None):
        self.truth, self.record_rule, self.calls = truth, record_rule, 0

    def answer(self, state, questions):
        self.calls += 1
        out = {}
        for k, q in questions.items():
            if q.type == "noul":
                y = bool(self.record_rule(state))
                out[k] = [0.02, 0.98] if y else [0.98, 0.02]
                continue
            role = q.instructions.split(" is ", 1)[1].rstrip("?")
            want = self.truth[role]
            hits = [i for i, o in enumerate(q.options) if _value_in(o, want)]
            assert hits, (role, want, q.options)
            out[k] = [0.9 if i == hits[0] else 0.1 / (len(q.options) - 1) for i in range(len(q.options))]
        return EngineResult(probs=out)


def _value_in(label: str, want) -> bool:
    if isinstance(want, str) and not want[:1].isdigit():  # a field name
        return label.startswith(f"{want}:")
    if "[" in label:  # text context: the candidate itself is the bracketed part
        label = label[label.index("[") + 1:label.index("]")]
    if isinstance(want, dt.date):
        return any(d == want for d in _dates(label))
    return parse_number(label.split(": ", 1)[-1]) == pytest.approx(want)


def _dates(label):
    from os1.compute import _dates_in
    return [d for _, _, d in _dates_in(label)]


def _truth(name, item):
    st, c = item.state, item.meta["compute"]["operands"]
    if name in ("invoice_total", "invoice_threshold"):
        return {"the quantity": "qty", "the unit price": "unit_price"}, None
    if name == "paid_on_time":
        return {"the date the payment was received": dt.date.fromisoformat(c["paid"]),
                "the date the payment was due": dt.date.fromisoformat(c["due"])}, None
    if name == "nights":
        return {"the check-in date": dt.date.fromisoformat(st["check_in"]),
                "the check-out date": dt.date.fromisoformat(st["check_out"])}, None
    if name == "expired":
        return {"the date the certificate is valid until": dt.date.fromisoformat(c["valid_until"]),
                "the date the report was generated": dt.date.fromisoformat(c["today"])}, None
    if name == "balance_fee":
        return {"the account balance": parse_number(st["account_balance"]),
                "the transfer amount": parse_number(st["transfer_amount"]),
                "the fee percentage": parse_number(st["fee"])}, None
    if name == "log_failures":
        return {}, lambda line: int(line.split()[-1]) >= 500
    if name == "country_count":
        return {}, lambda rec: rec["ship_to"] == c["country"]
    raise KeyError(name)


@pytest.mark.parametrize("name", ["log_failures", "country_count", "invoice_total", "invoice_threshold",
                                  "paid_on_time", "nights", "expired", "balance_fee"])
def test_a_perfect_picker_gets_every_stress_item_right(name):
    rows = build_compute(40, seed=7)[f"compute_{name}"]
    for it in rows:
        truth, rule = _truth(name, it)
        eng = Oracle(truth, rule)
        probs, tr = answer_compute(eng, it.state, it.question, expr_for_stress(name, it.question))
        assert probs.index(max(probs)) == it.label, (it.id, tr)
        assert len(probs) == it.question.n_outcomes and sum(probs) == pytest.approx(1.0)


def test_dates_and_numbers_are_found_in_text_and_json():
    c = extract_candidates("Invoice issued 09 December 2025, due January 23, 2026. Paid $1,847.50 on 2026-01-29.")
    dates = [x.value for x in c if x.kind == "date"]
    assert dates == [dt.date(2025, 12, 9), dt.date(2026, 1, 23), dt.date(2026, 1, 29)]
    nums = [x.value for x in c if x.kind == "number"]
    assert 1847.5 in nums and 2025.0 not in nums and 29.0 not in nums  # date parts are not numbers
    j = extract_candidates({"booking": {"check_in": "2026-08-04"}, "fee": "1.5% of the amount", "n": 3})
    assert [(x.kind, x.label) for x in j] == [("date", "booking.check_in: 2026-08-04"),
                                              ("number", "fee: ...[1.5%] of the amount..."), ("number", "n: 3")]
    # a value's label keeps its own description, not the next field's
    c = extract_candidates("Certificate issued June 03, 2025, valid until July 05, 2026. Payment due 01 August 2025.")
    labels = [x.label for x in c if x.kind == "date"]
    assert labels[0] == "...Certificate issued [June 03, 2025]..." and "valid until [July 05, 2026]" in labels[1]
    assert "valid until" not in labels[0]


def test_records_are_lines_or_the_longest_list():
    assert records_of("a\n\nb\nc") == ["a", "b", "c"]
    assert records_of({"meta": [1], "orders": [{"x": 1}, {"x": 2}]}) == [{"x": 1}, {"x": 2}]


def test_confidence_follows_the_picks_and_numbers_map_to_options():
    q = Question("choice", "How many?", ["3", "4", "5", "6"])
    top = 0.25 + 0.75 * 0.9
    assert to_distribution(q, 5, 0.9) == pytest.approx([(1 - top) / 3, (1 - top) / 3, top, (1 - top) / 3])
    assert to_distribution(Question("noul", "?"), True, 0.8) == pytest.approx([0.1, 0.9])
    # a computed answer stays on top however low the confidence (a 30-record count multiplies 30 certainties)
    low = to_distribution(q, 5, 0.04)
    assert low.index(max(low)) == 2 and low[2] > 0.25
    no = to_distribution(Question("noul", "?"), False, 0.1)
    assert no[0] > no[1]
    money = Question("choice", "Total?", ["$1,836.52", "$2,030.17"])
    assert to_distribution(money, 2030.17, 0.9)[1] == pytest.approx(0.95)


def test_expressions_combine_roles_and_constants():
    state = {"balance": "$1,020.00", "amount": "$1,000.00", "fee": "2%"}
    eng = Oracle({"the balance": 1020.0, "the amount": 1000.0, "the fee": 2.0})
    tr = evaluate(eng, state, Compare(Number("the balance"), ">=", Number("the amount") * (1 + Number("the fee") / 100)))
    assert tr.value is True and eng.calls == 1  # all roles asked in one engine call
    tr = evaluate(Oracle({"a": dt.date(2026, 1, 1), "b": dt.date(2026, 1, 31)}),
                  "from 2026-01-01 to 2026-01-31", DaysBetween(Date("a"), Date("b")))
    assert tr.value == 30


def test_a_missing_operand_is_reported_not_guessed():
    with pytest.raises(LookupError):
        evaluate(Oracle({}), "no dates here", DaysBetween(Date("a"), Date("b")))


@pytest.mark.parametrize("readout", ["letters", "qfirst"])
def test_runs_on_a_real_model_engine(tiny_qwen_dir, readout):
    from os1.engine import DecisionEngine
    from sysonebench.backends import HFLocalBackend

    be = HFLocalBackend(tiny_qwen_dir, device="cpu")
    be.readout = readout
    eng = DecisionEngine(be)
    for name, rows in build_compute(2, seed=1).items():
        probs, tr = answer_compute(eng, rows[0].state, rows[0].question, expr_for_stress(name[8:], rows[0].question))
        assert len(probs) == rows[0].question.n_outcomes and 0 < tr.confidence <= 1 and tr.calls >= 1
