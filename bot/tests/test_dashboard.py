"""Дашборд SLI (ревью п. 3, 7): квантили не показываются на малой выборке, статус SLO — по
интервалу, а не по точке; оценка 👍/👎 — одна на ход; повторы инструментов считаются."""
from __future__ import annotations

import json

from harness.dashboard import MIN_N, Turn, compute, from_logs, verdict_share


def turn(i: int, latency: float, kind: str = "answer", reason: str = "grounded_answer", **kw) -> Turn:
    return Turn(trace_id=f"t{i}", ts=1796700000 + i, name="turn", kind=kind, reason=reason,
                path=["input_check", "domain", "retrieve", "evidence_gate", "generate", "validate", "final"],
                decisions={"domain": "in"}, latency_ms=latency, cost=0.3, cost_max=0.3, cost_unknown_calls=0,
                llm_calls=1, prompt_tokens=1000,
                completion_tokens=100, steps=7, **kw)


def test_no_p95_on_small_sample_and_unsure_status():
    s = compute([turn(i, 1000 + i) for i in range(20)], {})
    assert s["latency_ms"]["p95"] is None and s["latency_ms"]["p95_ci95"] is None
    assert s["tools"]["llm"]["ci95"][0] < 0.99                        # 20 из 20 — ещё не «≥ 99%»
    assert verdict_share(s["tools"]["llm"], .99, True) == "unsure"


def test_p95_with_interval_on_enough_turns():
    s = compute([turn(i, 1000 + 10 * i) for i in range(MIN_N[0.95])], {})
    lo, hi = s["latency_ms"]["p95_ci95"]
    assert lo <= s["latency_ms"]["p95"] <= hi


def test_feedback_counts_last_rating_per_turn(tmp_path):
    log = tmp_path / "log.jsonl"
    rows = [{"event": "turn", "ts": "2026-12-08T12:00:00.000+03:00", "trace_id": "a", "turn": "turn",
             "kind": "answer", "reason": "grounded_answer", "path": ["final"], "latency_ms": 1000,
             "step_ms": [["retrieve", 5.0], ["retrieve", 7.0]],
             "tool_attempts": {"retrieve": {"attempts": 2, "failed": 1}}}]
    rows += [{"event": "feedback", "trace_id": "a", "rating": r} for r in ("down", "down", "down", "up")]
    log.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    turns, fb = from_logs([log])
    assert fb == {"a": 1.0}                                          # пять нажатий — одна оценка, последняя
    s = compute(turns, fb)
    assert s["feedback"]["up"]["N"] == 1 and s["feedback"]["up"]["n"] == 1
    assert s["nodes_ms"]["retrieve"]["n"] == 2                       # повторный проход узла не потерян
    assert s["tool_attempts"]["retrieve"]["calls_retried"] == 1
    assert s["tool_attempts"]["retrieve"]["attempt_ok"]["share"] == 0.5
