"""Дашборд SLI из телеметрии (design doc 3.5, 9): считает по трейсам Langfuse или по
структурированным логам, а не по ручному прогону.

    # прогон харнесса — по тегу run_id в Langfuse
    .venv/bin/python -m harness.dashboard --run run_rag_dev_20261206_182336
    # живой бот за период (окружение pilot), например за последние 7 дней
    .venv/bin/python -m harness.dashboard --env pilot --days 7
    # без Langfuse — по логам (logs.jsonl прогона или bot/data/polybot.log.jsonl)
    .venv/bin/python -m harness.dashboard --logs harness/results/run_…/logs.jsonl

Результат: `dashboard.html` (самодостаточная страница: плитки SLI со статусом SLO, графики с
подсказками и таблицами) и `sli.json` (те же числа — для design doc). По умолчанию — в папку
прогона (`--run`) или в `harness/results/dashboards/`.

Что считается (определения — 3.5): ходы и действия с черновиком; полный ответ P50/P95/P99
(M13; TTFT = полному ответу: ответ не стримится); доля ходов дольше 15 с; обрывы по дедлайну;
успешность инструментов по отдельности (M20: поиск, LLM, черновик); валидный ответ модели (M21);
доли видов ответа и причин; предложение консультанта среди доменных ходов (M17); стоимость и
токены на ход; число шагов на ход и хвост; время узлов P50/P95; 👍/👎 (M09) по оценкам Langfuse.
Метрики, которым нужна разметка (M01–M06, M22), — в summary.json харнесса, не здесь.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from harness.run import wilson
from polybot.errors import ToolErrorKind
from polybot.settings import BOT_DIR, Settings

RESULTS = BOT_DIR / "harness" / "results"
MSK = ZoneInfo("Europe/Moscow")
TOOL_KINDS = {str(k) for k in ToolErrorKind}
SLO_P95_MS = 15_000


# ---------------------------------------------------------------- данные
@dataclass
class Turn:
    """Один ход (или действие с черновиком) в общем виде — из трейса Langfuse или строки лога."""

    trace_id: str
    ts: float
    name: str                                   # turn | handoff_confirm | handoff_decline | handoff_cancel
    kind: str
    reason: str | None
    path: list[str]                             # узлы
    decisions: dict[str, str]                   # узел → решение
    latency_ms: float
    cost: float
    cost_max: float
    cost_unknown_calls: int
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    steps: int
    step_ms: list[tuple[str, float]] = field(default_factory=list)     # (узел, мс) — каждый проход
    tool_attempts: dict[str, dict[str, int]] = field(default_factory=dict)
    sample_rate: float = 1.0
    deadline_hit: bool = False
    errors: list[str] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)          # state_summary (polybot/logs.py)


def _split_path(path: list[str]) -> tuple[list[str], dict[str, str]]:
    nodes, dec = [], {}
    for p in path:
        node, _, d = p.partition(":")
        nodes.append(node)
        if d:
            dec[node] = d
    return nodes, dec


def _turn(trace_id: str, ts: float, name: str, m: dict[str, Any]) -> Turn:
    nodes, dec = _split_path(m.get("path") or [])
    return Turn(trace_id=trace_id, ts=ts, name=name, kind=str(m.get("kind")), reason=m.get("reason"),
                path=nodes, decisions=dec, latency_ms=float(m.get("latency_ms") or 0),
                cost=float(m.get("cost_rub", m.get("cost")) or 0),
                cost_max=float(m.get("cost_rub_max", m.get("cost_rub", m.get("cost"))) or 0),
                cost_unknown_calls=int(m.get("cost_unknown_calls") or 0), llm_calls=int(m.get("llm_calls") or 0),
                prompt_tokens=int(m.get("prompt_tokens") or 0),
                completion_tokens=int(m.get("completion_tokens") or 0),
                steps=int(m.get("steps") or len(nodes)), step_ms=_step_ms(m.get("step_ms")),
                tool_attempts=m.get("tool_attempts") or {},
                sample_rate=float(m.get("sample_rate") or 1.0),
                deadline_hit=bool(m.get("deadline_hit")), errors=m.get("errors") or [],
                state=m.get("state") or {})


def _step_ms(v: Any) -> list[tuple[str, float]]:
    """Время узлов: список пар (новый формат) или словарь (трейсы до 08.12.2026)."""
    if isinstance(v, dict):
        return list(v.items())
    return [(n, ms) for n, ms in (v or [])]


def from_logs(files: list[Path]) -> tuple[list[Turn], dict[str, float]]:
    """Ходы и оценки 👍/👎 из JSON-логов. Оценка — последняя по времени на ход."""
    out, feedback = [], {}
    for f in files:
        for line in f.open(encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("event") == "feedback":
                feedback[r["trace_id"]] = 1.0 if r.get("rating") == "up" else 0.0
            if r.get("event") != "turn":
                continue
            ts = datetime.fromisoformat(r["ts"]).timestamp()
            name = r.get("turn")
            if name is None:                                  # логи до 08.12.2026 — по первому узлу
                nodes, _ = _split_path(r.get("path") or [])
                name = nodes[0] if nodes and nodes[0].startswith("handoff_") and nodes[0] != "handoff_offer" else "turn"
            out.append(_turn(r["trace_id"], ts, name, r))
    return out, feedback


DELIVERY = ("tg_ttft_ms", "tg_e2e_ms", "in_lag_ms", "send_ms")


def delivery_from_logs(files: list[Path]) -> dict[str, dict[str, float]]:
    """Доставка в Telegram (событие `delivery` шлюза) по trace_id хода."""
    out: dict[str, dict[str, float]] = {}
    for f in files:
        for line in f.open(encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("event") == "delivery" and r.get("trace_id"):
                out[r["trace_id"]] = {k: float(r[k]) for k in DELIVERY if k in r}
    return out


class Langfuse:
    def __init__(self, settings: Settings):
        import httpx

        cfg = settings.tracing
        self.base = f"{cfg.host}/api/public"
        self.http = httpx.Client(auth=(cfg.public_key, cfg.secret_key.get_secret_value()), timeout=120)

    def _pages(self, path: str, params: dict[str, Any]):
        page = 1
        while True:
            r = self.http.get(f"{self.base}{path}", params={**params, "page": page, "limit": 100})
            r.raise_for_status()
            body = r.json()
            yield from body["data"]
            if page >= body["meta"].get("totalPages", 1):
                return
            page += 1

    def turns(self, tag: str | None, env: str | None, since: datetime | None,
              until: datetime | None) -> list[Turn]:
        params: dict[str, Any] = {"orderBy": "timestamp.asc"}
        if tag:
            params["tags"] = tag
        if env:
            params["environment"] = env
        if since:
            params["fromTimestamp"] = since.isoformat()
        if until:
            params["toTimestamp"] = until.isoformat()
        out = []
        for t in self._pages("/traces", params):
            m = dict(t.get("metadata") or {})
            tags = t.get("tags") or []
            # kind/reason — из тегов (есть у всех трейсов), метаданные дополняют
            for tg in tags:
                k, _, v = tg.partition(":")
                if k in ("kind", "reason") and v:
                    m.setdefault(k, None if v == "-" else v)
            m.setdefault("latency_ms", (t.get("latency") or 0) * 1000)
            ts = datetime.fromisoformat(t["timestamp"].replace("Z", "+00:00")).timestamp()
            out.append(_turn(t["id"], ts, t.get("name") or "turn", m))
        return out

    def feedback(self, turns: list[Turn], env: str | None) -> dict[str, float]:
        """Оценки 👍/👎 за период этих ходов (и в их окружении), по одной на ход — последняя.
        Повторное нажатие с 08.12.2026 обновляет оценку по score_id; дедупликация здесь — для
        старых данных, где повтор создавал новую оценку."""
        if not turns:
            return {}
        ids = {t.trace_id for t in turns}
        params: dict[str, Any] = {"name": "user_feedback",
                                  "fromTimestamp": datetime.fromtimestamp(min(t.ts for t in turns) - 1,
                                                                          timezone.utc).isoformat()}
        if env:
            params["environment"] = env
        latest: dict[str, tuple[str, float]] = {}
        for sc in self._pages("/v2/scores", params):
            tid = sc.get("traceId")
            if tid in ids and (tid not in latest or sc["timestamp"] > latest[tid][0]):
                latest[tid] = (sc["timestamp"], float(sc["value"]))
        return {tid: v for tid, (_, v) in latest.items()}


    def delivery(self, turns: list[Turn], env: str | None) -> dict[str, dict[str, float]]:
        """Оценки `delivery_*_ms`, которые шлюз Telegram пишет на трейс хода после отправки."""
        if not turns:
            return {}
        ids = {t.trace_id for t in turns}
        since = datetime.fromtimestamp(min(t.ts for t in turns) - 1, timezone.utc).isoformat()
        out: dict[str, dict[str, float]] = defaultdict(dict)
        for name in DELIVERY:
            params: dict[str, Any] = {"name": f"delivery_{name}", "fromTimestamp": since}
            if env:
                params["environment"] = env
            for sc in self._pages("/v2/scores", params):
                if sc.get("traceId") in ids:
                    out[sc["traceId"]][name] = float(sc["value"])
        return dict(out)


# ---------------------------------------------------------------- расчёт SLI
def q(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 1)


def share(n: int, d: int) -> dict[str, Any]:
    """Доля с 95% интервалом Уилсона: по нему, а не по точке, решается статус SLO."""
    return {"n": n, "N": d, "share": round(n / d, 4) if d else None, "ci95": wilson(n, d)}


# Меньше точек — квантиль не показываем: P95 по 20 ходам — это второе значение сверху (ревью п. 7)
MIN_N = {0.5: 10, 0.95: 60, 0.99: 300}


def quantile_ci(xs: list[float], p: float) -> list[float] | None:
    """95% интервал для квантиля по порядковым статистикам (без предположений о распределении)."""
    n = len(xs)
    if n < MIN_N.get(p, 1):
        return None
    s = sorted(xs)
    half = 1.96 * math.sqrt(n * p * (1 - p))
    lo, hi = max(int(math.floor(n * p - half)), 0), min(int(math.ceil(n * p + half)), n - 1)
    return [round(s[lo], 1), round(s[hi], 1)]


def q_min(xs: list[float], p: float) -> float | None:
    return q(xs, p) if len(xs) >= MIN_N.get(p, 1) else None


def verdict_share(s: dict[str, Any], target: float, higher_is_better: bool) -> str | None:
    """good / critical / unsure по интервалу доли; None — данных нет."""
    if not s["N"] or s["ci95"] is None:
        return None
    lo, hi = s["ci95"]
    if higher_is_better:
        return "good" if lo >= target else ("critical" if hi < target else "unsure")
    return "good" if hi <= target else ("critical" if lo > target else "unsure")


def tool_failed(reason: str | None, prefix: str) -> bool:
    if not reason or not reason.startswith(prefix):
        return False
    return reason[len(prefix):] in TOOL_KINDS


def compute(turns: list[Turn], feedback: list[float] | None,
            delivery: dict[str, dict[str, float]] | None = None) -> dict[str, Any]:
    graph = [t for t in turns if t.name == "turn"]
    actions = [t for t in turns if t.name != "turn"]
    lat = [t.latency_ms for t in graph]
    n = len(graph)

    retrieve = [t for t in graph if "retrieve" in t.path]
    llm = [t for t in graph if "generate" in t.path and t.reason != "generation_disabled"]
    handoff = [t for t in actions if t.name in ("handoff_confirm", "handoff_cancel")
               and t.reason not in ("handoff_nothing", "handoff_duplicate", "handoff_stale")]
    validated = [t for t in graph if "validate" in t.path]
    domain_in = [t for t in graph if t.decisions.get("domain") == "in"]
    answers = [t for t in graph if t.kind == "answer"]

    node_ms: dict[str, list[float]] = defaultdict(list)
    for t in turns:
        for node, ms in t.step_ms:
            node_ms[node].append(ms)

    ts = [t.ts for t in turns]
    by_day: dict[str, list[Turn]] = defaultdict(list)
    for t in graph:                                       # дни — по Москве (рабочее окно 3.5)
        by_day[datetime.fromtimestamp(t.ts, MSK).strftime("%Y-%m-%d")].append(t)

    tool_tries: dict[str, dict[str, int]] = defaultdict(lambda: {"attempts": 0, "failed": 0, "calls_retried": 0})
    for t in turns:
        for tool, a in t.tool_attempts.items():
            tool_tries[tool]["attempts"] += a["attempts"]
            tool_tries[tool]["failed"] += a["failed"]
            tool_tries[tool]["calls_retried"] += a["failed"] > 0
    rates = {t.sample_rate for t in turns}

    fb = list((feedback or {}).values())
    return {
        "period": {"from": datetime.fromtimestamp(min(ts), MSK).strftime("%Y-%m-%d %H:%M МСК") if ts else None,
                   "to": datetime.fromtimestamp(max(ts), MSK).strftime("%Y-%m-%d %H:%M МСК") if ts else None},
        "sample_rate": min(rates) if rates else 1.0,
        "turns": n, "handoff_actions": len(actions),
        "latency_ms": {"p50": q_min(lat, .5), "p95": q_min(lat, .95), "p99": q_min(lat, .99),
                       "p95_ci95": quantile_ci(lat, .95), "n": n, "min_n": MIN_N,
                       "max": max(lat) if lat else None, "mean": round(sum(lat) / n, 1) if n else None},
        "ttft_note": "ответ не стримится: время до первого токена = время полного ответа; "
                     "TTFT и e2e пользователя в Telegram — блок delivery",
        "delivery": delivery_metrics(graph, delivery or {}),
        "slower_than_15s": share(sum(x > SLO_P95_MS for x in lat), n),
        "deadline_hit": share(sum(t.deadline_hit for t in graph), n),
        "internal_error": share(sum(t.reason == "internal_error" for t in graph), n),
        "tools": {
            "retrieve": share(sum(not tool_failed(t.reason, "retrieval_") for t in retrieve), len(retrieve)),
            "llm": share(sum(not tool_failed(t.reason, "llm_") for t in llm), len(llm)),
            "handoff": share(sum(not (tool_failed(t.reason, "handoff_") or tool_failed(t.reason, "handoff_cancel_"))
                                 for t in handoff), len(handoff)),
        },
        # попытки, включая повторы: сколько первых попыток падало и сколько вызовов спас повтор
        "tool_attempts": {k: {**v, "attempt_ok": share(v["attempts"] - v["failed"], v["attempts"])}
                          for k, v in sorted(tool_tries.items())},
        "tool_failures": dict(Counter(t.reason for t in graph
                                      if tool_failed(t.reason, "retrieval_") or tool_failed(t.reason, "llm_"))),
        "valid_llm_answer": share(sum(not (t.reason or "").startswith("validation_") for t in validated),
                                  len(validated)),
        "validation_failures": dict(Counter(t.reason for t in validated
                                            if (t.reason or "").startswith("validation_"))),
        "kinds": dict(Counter(t.kind for t in graph).most_common()),
        "reasons": dict(Counter(t.reason or "-" for t in graph).most_common()),
        "handoff_in_domain": share(sum(t.kind == "handoff" for t in domain_in), len(domain_in)),
        "refuse": share(sum(t.kind == "refuse" for t in graph), n),
        "fallback": share(sum(t.kind == "fallback" for t in graph), n),
        "cost_rub": {"total": round(sum(t.cost for t in turns), 3),
                     # вызовы LLM без данных о токенах: стоимость неизвестна, оценка сверху — total_max
                     "unknown_calls": sum(t.cost_unknown_calls for t in turns),
                     "total_max": round(sum(t.cost_max for t in turns), 3),
                     "per_turn": round(sum(t.cost for t in graph) / n, 4) if n else None,
                     "per_llm_turn": round(sum(t.cost for t in llm) / len(llm), 4) if llm else None,
                     "p95_per_turn": q([t.cost for t in graph], .95)},
        "tokens_per_llm_turn": {
            "prompt": round(sum(t.prompt_tokens for t in llm) / len(llm)) if llm else None,
            "completion": round(sum(t.completion_tokens for t in llm) / len(llm)) if llm else None},
        "steps": {"mean": round(sum(t.steps for t in graph) / n, 2) if n else None,
                  "p95": q_min([t.steps for t in graph], .95), "max": max((t.steps for t in graph), default=None),
                  "hist": dict(sorted(Counter(t.steps for t in graph).items()))},
        "nodes_ms": {k: {"n": len(v), "p50": q(v, .5), "p95": q_min(v, .95)}
                     for k, v in sorted(node_ms.items(), key=lambda kv: -(q(kv[1], .95) or 0))},
        "feedback": {"up": share(sum(v >= 1 for v in fb), len(fb)), "rated_answers": share(len(fb), len(answers))},
        "by_day": {d: {"turns": len(v), "p95_ms": q_min([t.latency_ms for t in v], .95),
                       "cost_rub": round(sum(t.cost for t in v), 3),
                       "fallback": sum(t.kind == "fallback" for t in v)}
                   for d, v in sorted(by_day.items())},
        "latency_hist": latency_hist(lat),
        "state": state_metrics(graph),
    }


def delivery_metrics(graph: list[Turn], delivery: dict[str, dict[str, float]]) -> dict[str, Any]:
    """TTFT и e2e, которые видит пользователь Telegram: от получения сообщения сервером Telegram
    до первого / последнего доставленного сообщения ответа (`delivery_timings`, шлюз)."""
    rows = [delivery[t.trace_id] for t in graph if t.trace_id in delivery]
    out: dict[str, Any] = {"n": len(rows), "turns_without": len(graph) - len(rows), "min_n": MIN_N}
    for k in DELIVERY:
        xs = [r[k] for r in rows if k in r]
        out[k] = {"p50": q_min(xs, .5), "p95": q_min(xs, .95), "max": max(xs) if xs else None,
                  "slower_than_15s": share(sum(x > SLO_P95_MS for x in xs), len(xs)) if k == "tg_e2e_ms" else None}
    return out


CLARIFY_STOP = ("clarify_limit", "no_evidence_clarify_limit", "clarify_repeated", "no_evidence_after_clarify")


def state_metrics(graph: list[Turn]) -> dict[str, Any]:
    """Метрики состояния и контекста (design doc 6, 9.3). Тема не memory-heavy: «вытеснение» —
    это отрезанное бюджетом промпта, «нерелевантный фрагмент» — слабый фрагмент (косинус ниже
    порога опоры) в промпте и фрагменты, которые ответ не процитировал. Ходы до 09.12.2026 полей
    `state` не содержат — они не входят в знаменатели (`with_state`)."""
    st = [t for t in graph if t.state]
    # проблема закончилась ответом или консультантом: сколько уточнений на неё ушло
    closed = [t for t in st if t.kind in ("answer", "handoff") and t.state.get("clar_before") is not None]
    used = [int(t.state["clar_before"]) for t in closed]
    prompt = [t for t in st if "fragments" in t.state]
    answers = [t for t in prompt if t.kind == "answer" and t.state.get("cited")]
    frag_total = sum(t.state["fragments"] for t in answers)
    return {
        "with_state": {"n": len(st), "N": len(graph)},
        "clarifications_per_problem": {
            "problems": len(closed), "mean": round(sum(used) / len(used), 2) if used else None,
            "p95": q_min([float(x) for x in used], .95), "max": max(used, default=None),
            "hist": dict(sorted(Counter(used).items()))},
        "clarify_stops": dict(Counter(t.reason for t in graph if t.reason in CLARIFY_STOP)),
        "prompt_cut": {"fragments": share(sum(t.state.get("dropped_fragments", 0) > 0 for t in prompt), len(prompt)),
                       "history": share(sum(t.state.get("dropped_history", 0) > 0 for t in prompt), len(prompt))},
        "fragments_in_prompt": {"mean": round(sum(t.state["fragments"] for t in prompt) / len(prompt), 2)
                                if prompt else None,
                                "hist": dict(sorted(Counter(t.state["fragments"] for t in prompt).items()))},
        "weak_fragment_in_prompt": share(sum(t.state.get("weak_fragments", 0) > 0 for t in prompt), len(prompt)),
        "uncited_fragments": share(frag_total - sum(t.state.get("cited_in_prompt", 0) for t in answers),
                                   frag_total),
        "answer_not_top1": share(sum((t.state.get("best_cited_rank") or 1) > 1 for t in answers), len(answers)),
        "chain_max": max((int(t.state.get("chain") or 0) for t in st), default=None),
    }


def latency_hist(lat: list[float]) -> list[dict[str, Any]]:
    """Корзины по 1 с до 25 с (дедлайн хода) и «25+»."""
    bins = Counter(min(int(x // 1000), 25) for x in lat)
    return [{"label": f"{b}–{b + 1} с" if b < 25 else "25+ с", "lo": b, "n": bins.get(b, 0)}
            for b in range(0, 26)]


# ---------------------------------------------------------------- HTML
SLO = {  # плитка → (значение из sli, порог, «больше — лучше»)
    "M13 полный ответ P95": ("p95", SLO_P95_MS, False),
    "M20 поиск": ("retrieve", .99, True),
    "M20 LLM": ("llm", .99, True),
    "M21 валидный ответ модели": ("valid", .95, True),
    "Обрыв по дедлайну": ("deadline", .01, False),
}


def fmt_share(s: dict[str, Any]) -> str:
    return "—" if s["share"] is None else f"{100 * s['share']:.1f}%"


def fmt_ci(s: dict[str, Any]) -> str:
    return "" if not s.get("ci95") else f" · 95% ДИ {100 * s['ci95'][0]:.0f}–{100 * s['ci95'][1]:.0f}%"


def tile(title: str, value: str, sub: str, status: str | None = None) -> str:
    icon = {"good": ("✓", "SLO выполнен"), "critical": ("✕", "SLO нарушен"),
            "unsure": ("?", "мало данных для вывода"), None: ("", "")}[status]
    badge = (f'<span class="badge {status}"><span aria-hidden="true">{icon[0]}</span> {icon[1]}</span>'
             if status else "")
    return (f'<div class="tile"><div class="t-title">{html.escape(title)}</div>'
            f'<div class="t-value">{value}</div><div class="t-sub">{html.escape(sub)}</div>{badge}</div>')


def verdict_p95(lat: dict[str, Any]) -> str | None:
    ci = lat["p95_ci95"]
    if ci is None:
        return "unsure" if lat["n"] else None
    return "good" if ci[1] <= SLO_P95_MS else ("critical" if ci[0] > SLO_P95_MS else "unsure")


def bars_h(rows: list[tuple[str, float, str]], unit: str, title: str, slo: float | None = None,
           empty: str = "нет данных") -> str:
    """Горизонтальные столбцы, одна серия. rows: (подпись, значение, подсказка)."""
    if not rows:
        return f"<section><h2>{html.escape(title)}</h2><p class='muted'>{html.escape(empty)}</p></section>"
    w, lab, bh, gap = 640, 190, 18, 8
    vmax = max([v for _, v, _ in rows] + ([slo] if slo else [])) or 1
    h = len(rows) * (bh + gap) + 24
    scale = (w - lab - 70) / vmax
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(title)}">']
    for i, (name, v, tip) in enumerate(rows):
        y = i * (bh + gap)
        bw = max(v * scale, 1)
        out.append(f'<text x="{lab - 8}" y="{y + bh * .72}" text-anchor="end" class="lbl">{html.escape(name)}</text>')
        out.append(f'<rect class="bar" x="{lab}" y="{y}" width="{bw:.1f}" height="{bh}" rx="4" '
                   f'data-tip="{html.escape(tip)}"/>')
        out.append(f'<text x="{lab + bw + 6:.1f}" y="{y + bh * .72}" class="val">{v:g}{unit}</text>')
    if slo:
        x = lab + slo * scale
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="0" y2="{h - 20}" class="slo"/>'
                   f'<text x="{x + 4:.1f}" y="{h - 6}" class="lbl">SLO {slo:g}{unit}</text>')
    out.append("</svg>")
    table = "".join(f"<tr><td>{html.escape(n)}</td><td>{v:g}{unit}</td></tr>" for n, v, _ in rows)
    return (f"<section><h2>{html.escape(title)}</h2>{''.join(out)}"
            f"<details><summary>Таблица</summary><table>{table}</table></details></section>")


def hist(rows: list[dict[str, Any]], title: str, slo_lo: int | None, note: str) -> str:
    """Вертикальная гистограмма задержки (одна серия), линия SLO между корзинами."""
    w, h, pad_l, pad_b = 640, 220, 36, 34
    n = len(rows)
    vmax = max(r["n"] for r in rows) or 1
    bw = (w - pad_l - 8) / n
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(title)}">']
    for frac in (0.5, 1.0):                             # рецессивная сетка
        y = (h - pad_b) * (1 - frac) + 4
        out.append(f'<line x1="{pad_l}" x2="{w}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
                   f'<text x="{pad_l - 4}" y="{y + 4:.1f}" text-anchor="end" class="lbl">{round(vmax * frac)}</text>')
    for i, r in enumerate(rows):
        x = pad_l + i * bw
        bh = (h - pad_b - 4) * r["n"] / vmax
        if r["n"]:
            out.append(f'<rect class="bar" x="{x + 1:.1f}" y="{h - pad_b - bh:.1f}" width="{bw - 2:.1f}" '
                       f'height="{bh:.1f}" rx="2" data-tip="{r["label"]}: {r["n"]} ходов"/>')
        if i % 5 == 0:
            out.append(f'<text x="{x:.1f}" y="{h - pad_b + 14}" class="lbl">{r["lo"]} с</text>')
    out.append(f'<line x1="{pad_l}" x2="{w}" y1="{h - pad_b}" y2="{h - pad_b}" class="axis"/>')
    if slo_lo is not None:
        x = pad_l + slo_lo * bw
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="0" y2="{h - pad_b}" class="slo"/>'
                   f'<text x="{x + 4:.1f}" y="12" class="lbl">цель P95 ≤ 15 с</text>')
    out.append("</svg>")
    table = "".join(f"<tr><td>{r['label']}</td><td>{r['n']}</td></tr>" for r in rows if r["n"])
    return (f"<section><h2>{html.escape(title)}</h2><p class='muted'>{html.escape(note)}</p>{''.join(out)}"
            f"<details><summary>Таблица</summary><table>{table}</table></details></section>")


def grouped_nodes(nodes: dict[str, dict[str, Any]], title: str) -> str:
    """Время узлов: P50 и P95 (две серии одной единицы — мс), легенда + подписи P95."""
    rows = [(k, v["p50"] or 0, v["p95"] or 0, v["n"]) for k, v in nodes.items()]
    if not rows:
        return ""
    w, lab, bh, gap = 640, 150, 10, 12
    vmax = max(r[2] for r in rows) or 1
    scale = (w - lab - 80) / vmax
    h = len(rows) * (2 * bh + 2 + gap) + 8
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(title)}">']
    for i, (name, p50, p95, cnt) in enumerate(rows):
        y = i * (2 * bh + 2 + gap)
        out.append(f'<text x="{lab - 8}" y="{y + bh + 4}" text-anchor="end" class="lbl">{html.escape(name)}</text>')
        out.append(f'<rect class="s1" x="{lab}" y="{y}" width="{max(p50 * scale, 1):.1f}" height="{bh}" rx="3" '
                   f'data-tip="{html.escape(name)} P50: {p50:g} мс (n={cnt})"/>')
        out.append(f'<rect class="s2" x="{lab}" y="{y + bh + 2}" width="{max(p95 * scale, 1):.1f}" height="{bh}" '
                   f'rx="3" data-tip="{html.escape(name)} P95: {p95:g} мс (n={cnt})"/>')
        out.append(f'<text x="{lab + p95 * scale + 6:.1f}" y="{y + 2 * bh}" class="val">{p95:g} мс</text>')
    out.append("</svg>")
    legend = ('<div class="legend"><span><i class="sw s1"></i>P50</span>'
              '<span><i class="sw s2"></i>P95</span></div>')
    table = "".join(f"<tr><td>{html.escape(n)}</td><td>{a:g}</td><td>{b:g}</td><td>{c}</td></tr>"
                    for n, a, b, c in rows)
    return (f"<section><h2>{html.escape(title)}</h2>{legend}{''.join(out)}<details><summary>Таблица</summary>"
            f"<table><tr><th>узел</th><th>P50, мс</th><th>P95, мс</th><th>n</th></tr>{table}</table>"
            f"</details></section>")


CSS = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f6f6;--text-primary:#191919;
--text-secondary:#666666;--grid:#e4e4e4;--series-1:#257de0;--series-2:#f47230;
--good:#0aac23;--critical:#dc3c3d;--good-text:#006c10}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--surface-1:#191919;--surface-2:#222222;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333333;
--series-1:#338ced;--series-2:#e76624;--good-text:#0aac23}}
body{margin:0;background:var(--surface-1)}
.viz-root{font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:var(--text-primary);
background:var(--surface-1);max-width:1080px;margin:0 auto;padding:24px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:15px;margin:0 0 8px}h2.block{font-size:18px;margin:28px 0 4px}
.muted{color:var(--text-secondary);font-size:13px;margin:0 0 8px}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:12px;margin:20px 0}
.tile{background:var(--surface-2);border-radius:10px;padding:12px 14px}
.t-title{color:var(--text-secondary);font-size:12px}.t-value{font-size:24px;font-weight:600;margin:2px 0}
.t-sub{color:var(--text-secondary);font-size:12px}
.badge{display:inline-block;margin-top:6px;font-size:12px;font-weight:600}
.badge.good{color:var(--good-text)}.badge.critical{color:var(--critical)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:20px}
@media (max-width:900px){.grid2{grid-template-columns:1fr}}
section{background:var(--surface-2);border-radius:10px;padding:14px 16px;margin-bottom:20px}
svg{width:100%;height:auto;display:block}
.lbl{fill:var(--text-secondary);font-size:11px}.val{fill:var(--text-primary);font-size:11px}
.bar,.s1{fill:var(--series-1)}.s2{fill:var(--series-2)}
.bar:hover,.s1:hover,.s2:hover{opacity:.8}
.grid{stroke:var(--grid);stroke-width:1}.axis{stroke:var(--text-secondary);stroke-width:1}
.slo{stroke:var(--critical);stroke-width:1.5;stroke-dasharray:4 3}
.legend{display:flex;gap:16px;font-size:12px;color:var(--text-secondary);margin-bottom:6px}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.sw.s1{background:var(--series-1)}.sw.s2{background:var(--series-2)}
details{margin-top:8px;font-size:12px}table{border-collapse:collapse;margin-top:6px}
td,th{padding:2px 10px 2px 0;text-align:left;color:var(--text-primary)}
#tip{position:fixed;pointer-events:none;background:var(--text-primary);color:var(--surface-1);
font-size:12px;padding:4px 8px;border-radius:6px;display:none;z-index:9}
"""

JS = """
const tip=document.getElementById('tip');
document.querySelectorAll('[data-tip]').forEach(el=>{
 el.addEventListener('mousemove',e=>{tip.textContent=el.dataset.tip;tip.style.display='block';
  tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY+12)+'px';});
 el.addEventListener('mouseleave',()=>{tip.style.display='none';});});
"""


def delivery_value(d: dict[str, Any]) -> str:
    if not d["n"]:
        return "—"
    sec = lambda v: "—" if v is None else f"{v / 1000:.1f} с"  # noqa: E731
    return f"P50 {sec(d['tg_ttft_ms']['p50'])} / {sec(d['tg_e2e_ms']['p50'])}"


def delivery_sub(d: dict[str, Any]) -> str:
    if not d["n"]:
        return "нет событий доставки: прогон харнесса или логи до 13.12.2026"
    sec = lambda v: "—" if v is None else f"{v / 1000:.1f} с"  # noqa: E731
    e2e = d["tg_e2e_ms"]
    p95 = f"P95 e2e {sec(e2e['p95'])}" if e2e["p95"] is not None else f"P95 — нужно ≥ {MIN_N[0.95]} ходов"
    return (f"{d['n']} ходов · {p95} · максимум {sec(e2e['max'])} · Telegram → шлюз P50 "
            f"{sec(d['in_lag_ms']['p50'])} (±1 с) · отправка P50 {sec(d['send_ms']['p50'])}")


def render(s: dict[str, Any], title: str, source: str) -> str:
    lat, tools, tries = s["latency_ms"], s["tools"], s["tool_attempts"]
    p95 = lat["p95"]
    sec = lambda v: "—" if v is None else f"{v / 1000:.1f} с"  # noqa: E731
    p95_sub = (f"95% ДИ {sec(lat['p95_ci95'][0])}–{sec(lat['p95_ci95'][1])} · P50 {sec(lat['p50'])} · "
               f"P99 {sec(lat['p99'])}" if lat["p95_ci95"] else
               f"нужно ≥ {MIN_N[0.95]} ходов, "
               f"сейчас {lat['n']}")
    retry_sub = "; ".join(f"{k}: упало {v['failed']} из {v['attempts']} попыток, повтор нужен в "
                          f"{v['calls_retried']} вызовах" for k, v in tries.items()) or "попыток не записано"
    tiles = [
        tile("Ходов", str(s["turns"]), f"+ действий с черновиком: {s['handoff_actions']}"),
        tile("M13 полный ответ P95", sec(p95), p95_sub, verdict_p95(lat)),
        tile("Telegram: TTFT / e2e пользователя", delivery_value(s["delivery"]), delivery_sub(s["delivery"])),
        tile("Дольше 15 с", fmt_share(s["slower_than_15s"]),
             f"{s['slower_than_15s']['n']} из {s['turns']} · цель ≤ 5%{fmt_ci(s['slower_than_15s'])}",
             verdict_share(s["slower_than_15s"], .05, False)),
        tile("Обрыв по дедлайну хода", fmt_share(s["deadline_hit"]), f"цель ≤ 1%{fmt_ci(s['deadline_hit'])}",
             verdict_share(s["deadline_hit"], .01, False)),
        tile("M20 поиск без ошибки (вызов)", fmt_share(tools["retrieve"]),
             f"{tools['retrieve']['n']} из {tools['retrieve']['N']} · цель ≥ 99%{fmt_ci(tools['retrieve'])}",
             verdict_share(tools["retrieve"], .99, True)),
        tile("M20 LLM без ошибки (вызов)", fmt_share(tools["llm"]),
             f"{tools['llm']['n']} из {tools['llm']['N']} · цель ≥ 99%{fmt_ci(tools['llm'])}",
             verdict_share(tools["llm"], .99, True)),
        tile("Повторы инструментов", ", ".join(f"{k} {fmt_share(v['attempt_ok'])}" for k, v in tries.items()) or "—",
             "доля успешных попыток; " + retry_sub),
        tile("M20 черновик без ошибки", fmt_share(tools["handoff"]), f"{tools['handoff']['n']} из {tools['handoff']['N']}"),
        tile("M21 ответ модели прошёл проверку", fmt_share(s["valid_llm_answer"]),
             f"{s['valid_llm_answer']['n']} из {s['valid_llm_answer']['N']} · цель ≥ 95%{fmt_ci(s['valid_llm_answer'])}",
             verdict_share(s["valid_llm_answer"], .95, True)),
        tile("M17 консультант среди доменных", fmt_share(s["handoff_in_domain"]),
             f"{s['handoff_in_domain']['n']} из {s['handoff_in_domain']['N']} · S0 на dev 77,5%"),
        tile("Отказы / fallback", f"{fmt_share(s['refuse'])} / {fmt_share(s['fallback'])}",
             f"внутренних ошибок: {s['internal_error']['n']}"),
        tile("Стоимость на ход", f"{s['cost_rub']['per_turn']:.3f} ₽" if s["cost_rub"]["per_turn"] is not None else "—",
             f"с вызовом LLM {s['cost_rub']['per_llm_turn'] or 0:.3f} ₽ · всего {s['cost_rub']['total']:.2f} ₽"
             + (f" · ещё {s['cost_rub']['unknown_calls']} вызовов без данных о токенах, "
                f"всего не больше {s['cost_rub']['total_max']:.2f} ₽" if s["cost_rub"]["unknown_calls"] else "")),
        tile("Шагов на ход", f"{s['steps']['mean']}" if s["steps"]["mean"] else "—",
             f"P95 {s['steps']['p95']} · максимум {s['steps']['max']}"),
        tile("M09 👍 среди оценённых", fmt_share(s["feedback"]["up"]),
             f"оценено {s['feedback']['rated_answers']['n']} из {s['feedback']['rated_answers']['N']} ответов"),
    ]
    state_tiles, state_charts = state_block(s["state"])
    kinds = [(k, v, f"{k}: {v} ходов") for k, v in s["kinds"].items()]
    reasons = [(k, v, f"{k}: {v} ходов") for k, v in list(s["reasons"].items())[:14]]
    steps = [(f"{k} шагов", v, f"{k} шагов: {v} ходов") for k, v in s["steps"]["hist"].items()]
    fails = {**s["tool_failures"], **s["validation_failures"]}
    fail_rows = [(k, v, f"{k}: {v}") for k, v in sorted(fails.items(), key=lambda kv: -kv[1])]
    sample_note = (f"<p class='muted'><strong>Выборка трейсов {s['sample_rate']:.0%}:</strong> доли и квантили "
                   f"несмещённые, количества и суммы — только по попавшим в выборку ходам.</p>"
                   if s["sample_rate"] < 1 else "")
    days = "".join(f"<tr><td>{d}</td><td>{v['turns']}</td><td>{sec(v['p95_ms'])}</td>"
                   f"<td>{v['cost_rub']:.2f} ₽</td><td>{v['fallback']}</td></tr>" for d, v in s["by_day"].items())
    body = f"""
<div class="viz-root">
<h1>{html.escape(title)}</h1>
<p class="muted">Источник: {html.escape(source)} · период {s['period']['from']} — {s['period']['to']} ·
построено {time.strftime('%Y-%m-%d %H:%M')}. Определения SLI и SLO — design doc 3.5.
{html.escape(s['ttft_note'])}.</p>
{sample_note}
<div class="tiles">{''.join(tiles)}</div>
{hist(s['latency_hist'], 'Полный ответ: распределение по ходам', 15,
      'Корзины по 1 с; 25 с — дедлайн хода. Пунктир — цель P95.')}
<div class="grid2">
{grouped_nodes(s['nodes_ms'], 'Время узлов графа')}
{bars_h(kinds, '', 'Виды ответа')}
{bars_h(reasons, '', 'Причины ответа (топ-14)')}
{bars_h(fail_rows, '', 'Сбои инструментов и проверки ответа', empty='сбоев нет')}
{bars_h(steps, '', 'Число шагов на ход')}
<section><h2>По дням</h2><table><tr><th>день</th><th>ходов</th><th>P95</th><th>стоимость</th>
<th>fallback</th></tr>{days}</table></section>
</div>
<h2 class="block">Состояние и контекст</h2>
<p class="muted">Design doc 6, 9.3. Тема не memory-heavy: «вытеснение» — отрезанное бюджетом промпта, «нерелевантный фрагмент» — слабый фрагмент (косинус ниже порога опоры) в промпте и непроцитированные фрагменты.</p>
<div class="tiles">{state_tiles}</div>
<div class="grid2">{state_charts}</div>
</div><div id="tip" role="tooltip"></div>"""
    return (f"<!DOCTYPE html><html lang='ru'><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>{html.escape(title)}</title>"
            f"<style>{CSS}</style></head><body>{body}<script>{JS}</script></body></html>")


def state_block(st: dict[str, Any]) -> tuple[str, str]:
    """Плитки и графики метрик состояния (design doc 6)."""
    ws, cl = st["with_state"], st["clarifications_per_problem"]
    if not ws["n"]:
        msg = f"<p class='muted'>В этих ходах нет полей состояния (трейсы до 09.12.2026): 0 из {ws['N']}.</p>"
        return "", msg
    stops = ", ".join(f"{k} {v}" for k, v in st["clarify_stops"].items()) or "нет"
    cut = st["prompt_cut"]
    tiles = [
        tile("Уточнений на проблему", "—" if cl["mean"] is None else f"{cl['mean']}",
             f"среднее по {cl['problems']} проблемам (ответ или консультант) · P95 {cl['p95'] if cl['p95'] is not None else '—'}"
             f" · максимум {cl['max'] if cl['max'] is not None else '—'} · лимит 5"),
        tile("Остановки уточнений", str(sum(st["clarify_stops"].values())), stops),
        tile("Промпт обрезан: фрагменты", fmt_share(cut["fragments"]),
             f"{cut['fragments']['n']} из {cut['fragments']['N']} ходов с генерацией · бюджет 6 000 токенов"),
        tile("Промпт обрезан: история", fmt_share(cut["history"]),
             f"{cut['history']['n']} из {cut['history']['N']} ходов с генерацией"),
        tile("Фрагментов в промпте", "—" if st["fragments_in_prompt"]["mean"] is None
             else f"{st['fragments_in_prompt']['mean']}", "среднее на ход с генерацией, не больше 5"),
        tile("Слабый фрагмент в промпте", fmt_share(st["weak_fragment_in_prompt"]),
             f"{st['weak_fragment_in_prompt']['n']} из {st['weak_fragment_in_prompt']['N']} ходов: "
             "косинус ниже порога опоры"),
        tile("Непроцитированные фрагменты", fmt_share(st["uncited_fragments"]),
             f"{st['uncited_fragments']['n']} из {st['uncited_fragments']['N']} фрагментов в промптах ответов"),
        tile("Ответ не по лучшему фрагменту", fmt_share(st["answer_not_top1"]),
             f"{st['answer_not_top1']['n']} из {st['answer_not_top1']['N']} ответов: первый по рангу не процитирован"),
        tile("Ходов с полями состояния", f"{ws['n']} из {ws['N']}",
             f"максимальная цепочка уточнений: {st['chain_max']}"),
    ]
    clar = [(f"{k} уточн.", v, f"{k} уточнений: {v} проблем") for k, v in cl["hist"].items()]
    frags = [(f"{k} фрагм.", v, f"{k} фрагментов: {v} ходов") for k, v in st["fragments_in_prompt"]["hist"].items()]
    charts = (bars_h(clar, "", "Уточнений до итога проблемы") +
              bars_h(frags, "", "Фрагментов в промпте"))
    return "".join(tiles), charts


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", help="id прогона харнесса (тег в Langfuse)")
    src.add_argument("--env", help="окружение Langfuse (dev, pilot) — живой бот")
    src.add_argument("--logs", type=Path, nargs="+", help="файлы JSON-логов вместо Langfuse")
    ap.add_argument("--days", type=float, help="с --env: за последние N дней")
    ap.add_argument("--out", type=Path, help="папка для dashboard.html и sli.json")
    args = ap.parse_args()

    settings = Settings()
    if args.logs:
        turns, feedback = from_logs(args.logs)
        delivery = delivery_from_logs(args.logs)
        source = "логи " + ", ".join(str(p) for p in args.logs)
    else:
        lf = Langfuse(settings)
        since = datetime.now(timezone.utc) - timedelta(days=args.days) if args.days else None
        turns = lf.turns(args.run, args.env, since, None)
        feedback = lf.feedback(turns, args.env)
        delivery = lf.delivery(turns, args.env)
        source = f"Langfuse {settings.tracing.host}, " + (f"тег {args.run}" if args.run else f"окружение {args.env}")
    if not turns:
        raise SystemExit("нет ходов по этому фильтру")
    sli = compute(turns, feedback, delivery)
    out = args.out or (RESULTS / args.run if args.run and (RESULTS / args.run).exists()
                       else RESULTS / "dashboards" / time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    title = f"SLI: {args.run or args.env or 'логи'}"
    (out / "sli.json").write_text(json.dumps({"source": source, **sli}, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
    (out / "dashboard.html").write_text(render(sli, title, source), encoding="utf-8")
    lat = sli["latency_ms"]
    print(f"{sli['turns']} ходов: P50 {lat['p50']} мс, P95 {lat['p95']} мс; "
          f"LLM без ошибки {fmt_share(sli['tools']['llm'])}; M21 {fmt_share(sli['valid_llm_answer'])}; "
          f"стоимость на ход {sli['cost_rub']['per_turn']} ₽")
    print(f"→ {out / 'dashboard.html'}")


if __name__ == "__main__":
    main()
