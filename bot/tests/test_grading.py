"""Ручная оценка против M01a (ревью КТ3): ложноположительные/ложноотрицательные и пересчёт на прогон."""
from __future__ import annotations

import csv
import json

from harness.grading import GRADE_COLS, KEY, SHEET, score


def write(tmp_path, samples: dict, grades: dict) -> None:
    (tmp_path / KEY).write_text(json.dumps({"samples": samples}), encoding="utf-8")
    with (tmp_path / SHEET).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ID", *GRADE_COLS])
        w.writeheader()
        for sid, g in grades.items():
            w.writerow({"ID": sid, GRADE_COLS[0]: g, **{c: "" for c in GRADE_COLS[1:]}})


def k(case: str, proxy: str, stratum_size: int) -> dict:
    return {"case_id": case, "trace_id": "t" + case, "class": "K2", "m01a": "ok" if proxy == "да" else "fail",
            "proxy": proxy, "stratum": ["K2", proxy], "stratum_size": stratum_size}


def test_confusion_and_weighting(tmp_path):
    samples = {"S1": k("a", "да", 90), "S2": k("b", "да", 90), "S3": k("c", "нет", 10), "S4": k("d", "нет", 10),
               "S5": k("e", "да", 90)}
    write(tmp_path, samples, {"S1": "да", "S2": "нет", "S3": "Да", "S4": "нет", "S5": ""})   # S5 не оценён
    out = score(tmp_path)
    assert out["graded"] == 4 and out["not_graded"] == 1
    assert [x["case_id"] for x in out["false_positives"]] == ["b"]          # M01a «да», ответ плохой
    assert [x["case_id"] for x in out["false_negatives"]] == ["c"]          # M01a «нет», ответ хороший
    # страта «да» — 90 ходов прогона (оценено 2, вес 45), «нет» — 10 (оценено 2, вес 5)
    assert out["weighted_to_run"]["human_ok_share"] == round((45 + 5) / 100, 3)
    assert out["weighted_to_run"]["proxy_agreement"] == round((45 + 5) / 100, 3)
