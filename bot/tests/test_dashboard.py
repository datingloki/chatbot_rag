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


def test_state_metrics_from_turn_state():
    """Метрики состояния: уточнения на проблему, обрезка промпта, слабые и непроцитированные
    фрагменты; ходы без поля state не входят в знаменатель."""
    st = {"clar_before": 2, "clar_after": 2, "chain": 3, "fragments": 4, "weak_fragments": 1,
          "dropped_fragments": 1, "dropped_history": 0, "cited": 1, "cited_in_prompt": 1, "best_cited_rank": 2}
    turns = [turn(0, 1000, state=st),
             turn(1, 1000, state={**st, "weak_fragments": 0, "dropped_fragments": 0, "best_cited_rank": 1}),
             turn(2, 1000, kind="clarify", reason="clarify_limit", state={"clar_before": 5, "clar_after": 5}),
             turn(3, 1000)]                                                  # старый трейс без state
    s = compute(turns, {})["state"]
    assert s["with_state"] == {"n": 3, "N": 4}
    assert s["clarifications_per_problem"]["problems"] == 2 and s["clarifications_per_problem"]["mean"] == 2
    assert s["clarify_stops"] == {"clarify_limit": 1}
    assert s["prompt_cut"]["fragments"]["n"] == 1 and s["prompt_cut"]["fragments"]["N"] == 2
    assert s["weak_fragment_in_prompt"]["n"] == 1
    assert s["uncited_fragments"]["n"] == 6 and s["uncited_fragments"]["N"] == 8
    assert s["answer_not_top1"]["n"] == 1


def test_delivery_from_logs_gives_user_ttft_and_e2e(tmp_path):
    from harness.dashboard import delivery_from_logs, render

    log = tmp_path / "log.jsonl"
    rows = [{"event": "delivery", "trace_id": f"t{i}", "tg_ttft_ms": 2000 + i, "tg_e2e_ms": 2500 + i,
             "in_lag_ms": 300, "send_ms": 150} for i in range(10)]
    log.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    turns = [turn(i, 1000) for i in range(12)]                     # у двух ходов доставки нет
    s = compute(turns, {}, delivery_from_logs([log]))
    d = s["delivery"]
    assert d["n"] == 10 and d["turns_without"] == 2
    assert d["tg_ttft_ms"]["p50"] is not None and d["tg_e2e_ms"]["max"] == 2509
    assert d["tg_e2e_ms"]["p95"] is None                           # 10 ходов — P95 не показываем
    assert "Telegram: TTFT / e2e" in render(s, "t", "логи")
    assert compute(turns, {})["delivery"]["n"] == 0                # прогон харнесса: доставки нет
