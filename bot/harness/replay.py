"""Реплей хода по записанному трейсу (design doc 9): тот же граф, но классификатор домена,
поиск и LLM не вызываются — отвечают записанными в трейсе ответами. Без сети и затрат.

    # один ход прогона харнесса (traces.jsonl + кейс из набора для состояния сессии)
    .venv/bin/python -m harness.replay --run harness/results/run_rag_dev_… --trace <trace_id>
    # все ходы прогона: проверка, что реплей детерминирован (должно совпасть N из N)
    .venv/bin/python -m harness.replay --run harness/results/run_rag_dev_…
    # ход из Langfuse (Telegram или харнесс): трейс берётся по API
    .venv/bin/python -m harness.replay --langfuse <trace_id>
    # «что если»: другая настройка на тех же записанных ответах инструментов
    .venv/bin/python -m harness.replay --run … --set retrieval.min_score=0.6

Что сравнивается: путь с решениями узлов, вид ответа, причина, текст. Если с изменённой
настройкой граф доходит до инструмента, ответа которого в трейсе нет (например, теперь нужна
генерация, а в записи её не было), ход помечается `needs_live_call` — его надо прогнать вживую.

Ограничения: состояние сессии для харнесса восстанавливается из кейса набора (как в прогоне);
для Langfuse — из `state_before` узла `final` (счётчик уточнений, `pending`), без текста истории:
промпт пересобирается неполным, но ответ LLM всё равно берётся из записи. Кнопки передачи
консультанту (`handoff_*`) — не ход графа, их не переигрываем. Трейсы до 06.12.2026 не содержат
текстов фрагментов: реплей проходит, но фрагменты в промпте пустые.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from polybot.clients.llm import LLMResult
from polybot.errors import ToolError, ToolErrorKind
from polybot.schemas import Chunk, PendingClarification, SessionState
from polybot.settings import Settings

ERR_RE = re.compile(r"^\w+: (\w+)")
DOMAIN_EXTRA = {"with_history", "classifier_version", "dialogue_rule", "classifier_label"}


class Missing(Exception):
    """Граф пошёл туда, где в трейсе нет записанного ответа инструмента."""


def error_kind(text: str | None) -> ToolErrorKind:
    m = ERR_RE.match(text or "")
    try:
        return ToolErrorKind(m.group(1)) if m else ToolErrorKind.UNAVAILABLE
    except ValueError:
        return ToolErrorKind.UNAVAILABLE


@dataclass
class Recorded:
    """Что нужно для реплея одного хода — одинаково для traces.jsonl и Langfuse."""

    trace_id: str
    message: str
    steps: list[dict[str, Any]]                 # node, decision, output
    session: SessionState
    recorded: dict[str, Any] = field(default_factory=dict)   # kind, reason, text — для сравнения

    def step(self, node: str) -> dict[str, Any] | None:
        return next((s for s in self.steps if s["node"] == node), None)


# ---------------------------------------------------------------- записанные инструменты
class ReplayDomain:
    version = "replay"

    def __init__(self, rec: Recorded):
        self.rec = rec

    def predict(self, text: str, history: list[dict[str, str]] | None = None) -> dict[str, Any]:
        st = self.rec.step("domain")
        if st is None:
            raise Missing("domain")
        out = dict(st["output"])
        if "classifier_label" in out:            # правило диалога сработало поверх классификатора:
            out["label"] = out["classifier_label"]  # отдаём исходную метку, правило применится заново
        return {k: v for k, v in out.items() if k not in DOMAIN_EXTRA}


class ReplayRetriever:
    version = "replay"

    def __init__(self, rec: Recorded):
        self.rec = rec

    async def search(self, query: str, top_k: int, exclude_doc_ids: Iterable[str] = ()) -> list[Chunk]:
        st = self.rec.step("retrieve")
        if st is None:
            raise Missing("retrieve")
        out = st["output"]
        if "chunks" not in out:
            raise ToolError("retrieve", error_kind(out.get("error")), "записано в трейсе")
        return [Chunk(chunk_id=c["id"], text=c.get("text", ""), title=c.get("title", ""),
                      url=c.get("url", ""), score=c["score"],
                      meta=c.get("meta") or {"source": c.get("source"), "rank": c.get("rank")})
                for c in out["chunks"]]


class ReplayLLM:
    def __init__(self, rec: Recorded):
        self.rec = rec
        st = rec.step("generate") or {}
        self.model_name = (st.get("output") or {}).get("model", "replay")

    async def complete(self, messages, json_schema=None) -> LLMResult:
        st = self.rec.step("generate")
        out = (st or {}).get("output") or {}
        if st is None or ("raw" not in out and "error" not in out):
            raise Missing("generate")
        if "raw" not in out:
            raise ToolError("llm", error_kind(out.get("error")), "записано в трейсе")
        return LLMResult(text=out["raw"], model=self.model_name, prompt_tokens=out.get("prompt_tokens", 0),
                         completion_tokens=out.get("completion_tokens", 0), latency_ms=0.0)


# ---------------------------------------------------------------- источники записи
def _session_from_final(sid: str, steps: list[dict[str, Any]]) -> SessionState:
    st = next((s for s in steps if s["node"] == "final"), None)
    before = (st or {}).get("output", {}).get("state_before", {})
    s = SessionState(session_id=sid)
    s.clarifications = int(before.get("clarifications") or 0)
    if before.get("pending"):
        s.pending = PendingClarification(before["pending"])
    return s


def from_run(run: Path) -> list[Recorded]:
    from harness.run import SETS
    from harness.systems import seed_session

    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    if meta["set"] == "eval" and os.environ.get("HARNESS_ALLOW_EVAL") != "1":
        raise SystemExit("прогон по eval: реплей только с HARNESS_ALLOW_EVAL=1")
    set_file = SETS["eval" if meta["set"] == "eval" else "dev"]
    cases = {c["case_id"]: c for c in map(json.loads, set_file.open(encoding="utf-8"))}
    rows = {r["trace_id"]: r for r in map(json.loads, (run / "cases.jsonl").open(encoding="utf-8"))}
    out = []
    for tr in map(json.loads, (run / "traces.jsonl").open(encoding="utf-8")):
        row = rows[tr["trace_id"]]
        case = cases[tr["case_id"]]
        sid = f"{tr['case_id']}#r{tr['repeat']}"
        out.append(Recorded(
            trace_id=tr["trace_id"], message=case["input"]["user_message"], steps=tr["steps"],
            session=seed_session({**case, "case_id": sid}),
            recorded={"kind": _kind(row["action"]), "reason": row["reason"], "text": row["text"],
                      "path": [_dec(s) for s in tr["steps"]]}))
    return out


def from_langfuse(trace_id: str, settings: Settings) -> Recorded:
    import httpx

    cfg = settings.tracing
    r = httpx.get(f"{cfg.host}/api/public/traces/{trace_id}",
                  auth=(cfg.public_key, cfg.secret_key.get_secret_value()), timeout=60)
    r.raise_for_status()
    t = r.json()
    if t.get("name") != "turn":
        raise SystemExit(f"трейс {trace_id} — «{t.get('name')}», не ход графа: реплей не нужен")
    obs = sorted(t["observations"], key=lambda o: o["startTime"])
    root = next(o for o in obs if o["name"] == "turn")
    children = [o for o in obs if o.get("parentObservationId") == root["id"]]
    steps = [{"node": o["name"], "decision": (o.get("metadata") or {}).get("decision"),
              "output": o.get("output") or {}}
             for o in order_by_path(children, (t.get("metadata") or {}).get("path"))]
    out = t.get("output") or {}
    return Recorded(trace_id=trace_id, message=t["input"]["message"], steps=steps,
                    session=_session_from_final(t.get("sessionId") or "replay", steps),
                    recorded={"kind": out.get("kind"), "reason": out.get("reason"),
                              "text": out.get("text"), "path": [_dec(s) for s in steps]})


def order_by_path(children: list[dict[str, Any]], path: list[str] | None) -> list[dict[str, Any]]:
    """Шаги хода из Langfuse в порядке графа. startTime соседних узлов совпадает до миллисекунды,
    поэтому порядок берётся из `metadata.path` трейса (тот же путь, что в логе и `traces.jsonl`);
    служебные observation вне пути (`queue` с `acquired`) в шаги не входят. Без `path` — порядок startTime."""
    if not path:
        return children
    left = list(children)
    out = []
    for entry in path:
        node = entry.split(":", 1)[0]
        hit = next((o for o in left if o["name"] == node), None)
        if hit is not None:
            out.append(hit)
            left.remove(hit)
    return out


def _kind(action: str) -> str:
    from harness.systems import ACTION

    back = {v: str(k) for k, v in ACTION.items()}
    return back.get(action, action)


def _dec(step: dict[str, Any]) -> str:
    return f"{step['node']}:{step['decision']}" if step.get("decision") else step["node"]


# ---------------------------------------------------------------- реплей
def apply_overrides(settings: Settings, pairs: list[str]) -> None:
    for pair in pairs:
        key, _, raw = pair.partition("=")
        *path, last = key.split(".")
        obj = settings
        for p in path:
            obj = getattr(obj, p)
        cur = getattr(obj, last)
        val: Any = raw
        if isinstance(cur, bool):
            val = raw.lower() in ("1", "true", "yes")
        elif isinstance(cur, (int, float)) and cur is not None:
            val = type(cur)(raw)
        setattr(obj, last, val)


async def replay_one(rec: Recorded, settings: Settings) -> dict[str, Any]:
    from polybot.bot import Bot
    from polybot.pipeline.context import Services

    bot = Bot(settings, Services(domain=ReplayDomain(rec), llm=ReplayLLM(rec),
                                 retriever=ReplayRetriever(rec)))
    bot.channel = "replay"
    bot.store.save(rec.session)
    resp = await bot.respond(rec.session.session_id, rec.message)
    path = [_dec({"node": s.node, "decision": s.decision}) for s in resp.steps]
    missing = [s.error.split(": ", 1)[1] for s in resp.steps if s.error and s.error.startswith("Missing")]
    got = {"kind": str(resp.kind), "reason": resp.reason, "text": resp.text, "path": path}
    diff = [k for k in ("path", "kind", "reason", "text") if got[k] != rec.recorded.get(k)]
    status = "needs_live_call" if missing else ("same" if not diff else "changed")
    return {"trace_id": rec.trace_id, "status": status, "diff": diff, "missing": missing,
            "recorded": rec.recorded, "replayed": got}


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", type=Path, help="папка прогона харнесса")
    src.add_argument("--langfuse", metavar="TRACE_ID", help="трейс из Langfuse")
    ap.add_argument("--trace", help="только этот trace_id из прогона")
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    help="настройка на время реплея: retrieval.min_score=0.6 (можно несколько)")
    ap.add_argument("-v", "--verbose", action="store_true", help="печатать путь и текст каждого хода")
    args = ap.parse_args()

    import logging

    from polybot.logs import setup_logging

    setup_logging(level=logging.WARNING, stream_level=logging.ERROR)   # события хода не печатаем
    settings = Settings()
    settings.tracing.enabled = False          # реплей не пишет новых трейсов
    if args.langfuse:
        recs = [from_langfuse(args.langfuse, settings)]
    else:
        recs = from_run(args.run)
        if args.trace:
            recs = [r for r in recs if r.trace_id == args.trace]
            if not recs:
                raise SystemExit(f"в {args.run} нет трейса {args.trace}")
    apply_overrides(settings, args.overrides)

    async def run_all():
        return [await replay_one(r, settings) for r in recs]

    results = asyncio.run(run_all())
    counts: dict[str, int] = {}
    for res in results:
        counts[res["status"]] = counts.get(res["status"], 0) + 1
        if args.verbose or len(results) == 1 or res["status"] != "same":
            rec, got = res["recorded"], res["replayed"]
            print(f"\n{res['trace_id']}  {res['status'].upper()}"
                  + (f"  нет записи: {', '.join(res['missing'])}" if res["missing"] else ""))
            print(f"  было:  {rec['kind']} / {rec['reason']}  {' → '.join(rec['path'])}")
            print(f"  стало: {got['kind']} / {got['reason']}  {' → '.join(got['path'])}")
            if "text" in res["diff"] or args.verbose:
                print(f"  текст: {got['text'][:300]}")
    print(f"\nреплей: {len(results)} ходов — " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
          + (f"; настройки: {' '.join(args.overrides)}" if args.overrides else ""))


if __name__ == "__main__":
    main()
