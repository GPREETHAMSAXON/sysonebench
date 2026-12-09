import json

from os1 import checkset as cs
from sysonebench.schema import Item, Question, load_items, write_jsonl


def _data(tmp_path):
    d = tmp_path / "data"
    q = Question("choice", "q?", ["a", "b"])
    for src in ("ag_news", "emotion", "dbpedia"):
        rows = []
        for i in range(40):
            st = {"title": f"T{i}", "description": f"{src} encyclopedic entry number {i} " * 2} if src == "dbpedia" \
                else f"{src} text sample number {i} with enough characters"
            rows.append(Item(f"{src}-{i}", src, st, q, 0).to_dict())
        write_jsonl(d / f"{src}.jsonl", rows)
    mcp = tmp_path / "mcp_val_unsafe.jsonl"
    rows = []
    for i in range(30):
        raw = ["safe", "injection", "tool_poisoning"][i % 3]
        rows.append({"id": f"m{i}", "dataset": "mcp_val_unsafe", "label": int(raw != "safe"), "domain": "custom",
                     "state": {"tool_name": "read_file", "tool_description": "Read a file.",
                               "parameters": {"path": f"/tmp/{i}"}, "calling_context": "c", "human_reasoning": "x"},
                     "question": {"type": "noul", "instructions": "unsafe?", "options": None},
                     "meta": {"label_raw": raw}})
    mcp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d, mcp


def test_sample_spreads_sources_and_hides_reasoning(tmp_path):
    d, mcp = _data(tmp_path)
    cs.main(["sample", "--data", str(d), "--mcp", str(mcp), "--n", "12", "--out", str(tmp_path / "checks")])
    reg = [json.loads(x) for x in open(tmp_path / "checks" / "states_register.jsonl")]
    cpx = [json.loads(x) for x in open(tmp_path / "checks" / "states_complexity.jsonl")]
    dmg = [json.loads(x) for x in open(tmp_path / "checks" / "states_damage.jsonl")]
    assert len(reg) == len(cpx) == len(dmg) == 12
    assert {r["source"] for r in reg} == {"ag_news", "emotion", "dbpedia"}
    assert not {json.dumps(r["state"]) for r in reg} & {json.dumps(r["state"]) for r in cpx}  # disjoint texts
    assert all("human_reasoning" not in r["state"] for r in dmg)
    assert {r["source"] for r in dmg} == {"safe", "injection", "tool_poisoning"}


def test_label_loop_answers_skips_goes_back_and_quits():
    states = [{"cid": f"s{i}", "state": f"text {i}"} for i in range(4)]
    fams = [cs.FAM["t_register"], cs.FAM["t_formality"]]
    keys = iter(["1", "5",        # s0: formal / very formal
                 "3", "b",        # s1: back -> s0 asked again
                 "2", "3",        # s0 again: neutral / neutral
                 "x", "3", "1",   # s1: invalid key, then informal / very informal
                 "s",             # s2 skipped
                 "q"])            # quit at s3
    saves = []
    recs = cs.label_loop(states, fams, [], "ann", lambda _: next(keys), lambda _: None, save=saves.append)
    assert [(r["cid"], r["labels"]) for r in recs] == [
        ("s0", {"t_register": 1, "t_formality": 2}), ("s1", {"t_register": 2, "t_formality": 0}), ("s2", None)]
    assert len(saves[-1]) == 3
    # resuming continues at s3
    keys2 = iter(["2", "3"])
    recs2 = cs.label_loop(states, fams, recs, "ann", lambda _: next(keys2), lambda _: None)
    assert [r["cid"] for r in recs2] == ["s0", "s1", "s2", "s3"]


def test_build_writes_datasets_and_agreement(tmp_path, capsys):
    checks = tmp_path / "checks"
    states = [{"cid": f"damage-{i:03d}", "set": "damage", "source": "safe",
               "state": {"tool_name": "t", "parameters": {"i": i}}} for i in range(6)]
    write_jsonl(checks / "states_damage.jsonl", states)
    a = [{"cid": s["cid"], "annotator": "a", "labels": {"c_damage": i % 5}} for i, s in enumerate(states)]
    b = [{"cid": s["cid"], "annotator": "b", "labels": {"c_damage": min(4, i % 5 + (i == 2))}} for i, s in enumerate(states)]
    a[5]["labels"] = None  # skipped
    for name, recs in (("a", a), ("b", b)):
        write_jsonl(checks / "labels" / f"damage.{name}.jsonl", recs)
    cs.main(["build", "--annotator", "a", "--second", "b", "--checks", str(checks)])
    items = load_items(checks / "data" / "check_damage.jsonl")
    assert len(items) == 5 and items[0].question.type == "score" and items[0].meta["human"]
    assert [it.label for it in items] == [0, 1, 2, 3, 4]
    out = capsys.readouterr().out
    assert "agreement a vs b on c_damage: n=5 exact 0.80 within-one 1.00" in out


def test_weighted_kappa_bounds():
    assert cs._weighted_kappa([0, 1, 2, 3], [0, 1, 2, 3], 4) == 1.0
    assert cs._weighted_kappa([0, 3, 0, 3], [3, 0, 3, 0], 4) < 0


def test_anchor_adds_rubric_and_keeps_labels(tmp_path):
    from os1.tasks import FAMILIES

    fam = {f.id: f for f in FAMILIES}["t_formality"]
    it = Item("check_formality-r-001", "check_formality", "Herewith the parties agree.", fam.question(), 4, "text",
              {"family": "t_formality"})
    other = Item("x", "boolq", "t", Question("noul", "q?"), 1)
    a = cs.anchor_item(it, "_rubric")
    assert a.dataset == "check_formality_rubric" and a.label == 4 and list(a.question.options) == list(fam.options)
    assert a.question.instructions.startswith(fam.instructions) and "very formal: legal" in a.question.instructions
    assert cs.anchor_item(other) is other
    # found by instructions when meta has no family
    assert cs.family_of(Item("y", "tasks", "t", fam.question(), 0)) == "t_formality"
    write_jsonl(tmp_path / "check_formality.jsonl", [it.to_dict()])
    cs.main(["anchor", "--data", str(tmp_path), "--out", str(tmp_path)])
    got = load_items(tmp_path / "check_formality_rubric.jsonl")
    assert got[0].meta["rubric"] and got[0].id.endswith("_rubric")


def test_anchor_with_examples():
    from os1.tasks import FAMILIES

    fam = {f.id: f for f in FAMILIES}["c_damage"]
    it = Item("d1", "check_damage", {"tool_name": "t"}, fam.question(), 2, "tool_call", {"family": "c_damage"})
    a = cs.anchor_item(it, "_rubricx", examples=True)
    assert a.dataset == "check_damage_rubricx" and "One example of each level" in a.question.instructions
    assert "rm -rf" in a.question.instructions
    assert set(cs.EXAMPLES) == set(cs.RUBRIC) and all(set(cs.EXAMPLES[f]) == set(cs.RUBRIC[f]) for f in cs.RUBRIC)
