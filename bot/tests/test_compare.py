"""Парный bootstrap по case_id (ревью КТ3): повторы одного кейса — не независимые вопросы."""
from __future__ import annotations

import json

import numpy as np
from scipy import stats

from harness.compare import bootstrap, compare


def write_run(path, system: str, repeat: int, outcome) -> None:
    """outcome(case_index, repeat) → True, если маршрут верен."""
    path.mkdir()
    (path / "meta.json").write_text(json.dumps({"system": system, "set": "dev", "repeat": repeat}), encoding="utf-8")
    with (path / "cases.jsonl").open("w", encoding="utf-8") as f:
        for i in range(200):
            for rep in range(repeat):
                ok = outcome(i, rep)
                f.write(json.dumps({"case_id": f"C{i}", "repeat": rep, "class": "K2", "expected_action": "answer",
                                    "action": "answer" if ok else "offer_handoff", "route_ok": ok,
                                    "source_verdict": "source_ok", "latency_ms": 1000.0, "llm": {}}) + "\n")


def test_matches_scipy_paired_bootstrap():
    rng = np.random.default_rng(0)
    a = np.column_stack([rng.integers(0, 4, 300), np.full(300, 3)]).astype(float)       # 3 повтора на кейс
    b = np.column_stack([np.minimum(a[:, 0] + rng.integers(0, 2, 300), 3), np.full(300, 3)])
    ours = bootstrap(a, b, 10_000, seed=1)["diff_ci"]
    ref = stats.bootstrap((a[:, 0], a[:, 1], b[:, 0], b[:, 1]),
                          lambda na, da, nb, db, axis: nb.sum(axis) / db.sum(axis) - na.sum(axis) / da.sum(axis),
                          paired=True, vectorized=True, n_resamples=10_000, method="percentile",
                          random_state=2).confidence_interval
    assert abs(ours[0] - ref.low) < 0.01 and abs(ours[1] - ref.high) < 0.01


def test_case_interval_wider_than_rows_when_repeats_agree(tmp_path):
    write_run(tmp_path / "a", "s0", 1, lambda i, rep: i % 2 == 0)
    write_run(tmp_path / "b", "rag", 3, lambda i, rep: i % 3 != 0)        # повторы кейса совпадают
    m = compare(tmp_path / "a", tmp_path / "b", n_resamples=4000)["metrics"]["M01r"]
    case_w = m["b_ci"][1] - m["b_ci"][0]
    rows_w = m["b_wilson_rows"][1] - m["b_wilson_rows"][0]
    assert case_w > 1.4 * rows_w                                         # ≈ √3 шире
    assert m["verdict"] == "B лучше" and m["diff_ci"][0] > 0
    assert m["spread_b"] == [m["b"]] * 3                                 # разброс повторов — отдельно


def test_no_difference_is_not_proven(tmp_path):
    write_run(tmp_path / "a", "rag", 1, lambda i, rep: i % 2 == 0)
    write_run(tmp_path / "b", "rag", 1, lambda i, rep: (i % 2 == 0) != (i in (10, 13)))  # 2 кейса поменялись местами
    assert compare(tmp_path / "a", tmp_path / "b", n_resamples=4000)["metrics"]["M01r"]["verdict"] == "не доказано"
