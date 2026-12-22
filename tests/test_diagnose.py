import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from sysonebench.schema import Item, Question  # noqa: E402


def test_diagnose_finds_short_name_bias_and_easy_misses(tmp_path, capsys):
    import diagnose_choice as dc

    opts = ["a", "bb", "card_arrival_status", "lost_or_stolen_card"]
    items, mine, other = [], [], []
    for k in range(40):
        y = 2 + k % 2
        items.append(Item(id=f"i{k}", dataset="banking77", state=f"text {k}",
                          question=Question(type="choice", instructions="?", options=opts), label=y))
        p = [0.05] * 4
        p[0 if k % 4 == 0 else y] = 0.7  # every 4th item: picks the shortest name
        p[y] = max(p[y], 0.2)
        mine.append({"item_id": f"i{k}", "dataset": "banking77", "label": y, "backend": "os1",
                     "model": "os1:m", "run": 0, "probs": p})
        for j in range(3):
            q = [0.1] * 4
            q[y] = 0.7
            other.append({"item_id": f"i{k}", "dataset": "banking77", "label": y, "backend": "jev",
                          "model": f"v/m{j}", "run": 0, "probs": q})
    data = tmp_path / "data"
    data.mkdir()
    (data / "banking77.jsonl").write_text("".join(json.dumps(i.to_dict()) + "\n" for i in items))
    (tmp_path / "mine.jsonl").write_text("".join(json.dumps(p) + "\n" for p in mine))
    (tmp_path / "other.jsonl").write_text("".join(json.dumps(p) + "\n" for p in other))
    dc.main(["--dataset", "banking77", "--data", str(data), "--preds", str(tmp_path / "mine.jsonl"),
             "--model", "os1:m", "--others", str(tmp_path / "other.jsonl")])
    out = capsys.readouterr().out
    assert "| 0.750 | 1.000 |" in out  # top-1 0.75, top-3 1.0
    assert "shorter in 100% of misses" in out
    assert "10 of 10 misses are answered correctly by at least 80%" in out
