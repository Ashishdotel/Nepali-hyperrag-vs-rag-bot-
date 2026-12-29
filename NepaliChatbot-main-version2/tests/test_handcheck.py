import csv
import json
import os

from evaluation import handcheck as H


def _run(tmp_path):
    raw = tmp_path / "run" / "raw"
    raw.mkdir(parents=True)
    (tmp_path / "run" / "config.json").write_text(json.dumps({"systems": [{"name": "rag"}, {"name": "hybrid"}]}), encoding="utf-8")
    for system in ("rag", "hybrid"):
        with open(raw / f"{system}.jsonl", "w", encoding="utf-8") as f:
            for i in range(10):
                f.write(json.dumps({"question_id": f"q{i}", "system": system, "question": f"Q{i}",
                                    "expected_answer": "A", "answer": "A" if i % 2 else "B",
                                    "metrics": {"automatic": {"answer_correct": float(i % 2)},
                                                "llm_judged": {"judge_correct": float(i % 2)}}}) + "\n")
    return str(tmp_path / "run")


def test_make_is_blind_and_seeded_and_score_agrees(tmp_path):
    run = _run(tmp_path)
    p1, p2 = str(tmp_path / "a"), str(tmp_path / "b")
    assert H.make(run, p1, n=6, seed=1) == 6
    H.make(run, p2, n=6, seed=1)
    assert open(p1 + "_key.csv", encoding="utf-8-sig").read() == open(p2 + "_key.csv", encoding="utf-8-sig").read()
    header = open(p1 + "_sheet.csv", encoding="utf-8-sig").readline()
    assert "system" not in header and "judge" not in header
    rows = list(csv.DictReader(open(p1 + "_sheet.csv", encoding="utf-8-sig")))
    for r in rows:
        r["your_correct"] = "1" if r["model_answer"] == r["gold_answer"] else "0"
    with open(p1 + "_sheet.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    s = H.score(p1)
    assert s["marked"] == 6 and s["blank"] == []
    assert s["judge_correct"]["agreement"] == 1.0 and s["answer_correct"]["agreement"] == 1.0
    assert H.kappa([(1, 1), (0, 0)]) == 1.0 and H.kappa([(1, 0), (0, 1)]) == -1.0
