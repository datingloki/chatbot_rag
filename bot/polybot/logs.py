"""Структурированные логи (design doc 9): одна строка — один JSON с `trace_id`.

- `trace_id` текущего хода лежит в contextvar: его выставляет `Bot.respond`, и он попадает
  во все записи хода — из поиска, клиента LLM, оркестратора — без передачи через аргументы.
  По `trace_id` из лога находится трейс в Langfuse, запись в журнале `turns` и строка `cases.jsonl`.
- Итог хода — событие `turn`: вид ответа, причина, путь с решениями узлов, задержка, токены,
  стоимость, узлы с ошибкой. Этого хватает, чтобы восстановить путь хода по одному логу.
- Персональные данные (C08): текст сообщений и ответов в лог не пишется; `session_id` —
  только хешем (`session`); исключения — тип и текст ошибки инструмента, без входа.
"""
from __future__ import annotations

import contextvars
import json
import logging
import logging.handlers
import sys
from datetime import datetime
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from polybot.tracing import hash_id

if TYPE_CHECKING:
    from polybot.schemas import Response

_trace_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("trace_id", default=None)
# Поля LogRecord, которые не надо копировать в JSON как «extra»
_STD = set(vars(logging.LogRecord("", 0, "", 0, "", (), None))) | {"message", "asctime", "trace_id"}

turn_logger = logging.getLogger("polybot.turn")


@contextmanager
def trace_scope(trace_id: str) -> Iterator[None]:
    token = _trace_id.set(trace_id)
    try:
        yield
    finally:
        _trace_id.reset(token)


class TraceIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not getattr(record, "trace_id", None):
            record.trace_id = _trace_id.get()
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created).astimezone().isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "trace_id": getattr(record, "trace_id", None),
            "msg": record.getMessage(),
        }
        out.update({k: v for k, v in vars(record).items() if k not in _STD and not k.startswith("_")})
        if record.exc_info:
            exc = record.exc_info[1]
            out["error"] = f"{type(exc).__name__}: {exc}"
            out["stack"] = self.formatException(record.exc_info)
        return json.dumps(out, ensure_ascii=False, default=str)


RETENTION_DAYS = 90         # C08: как у SQLite и Langfuse


def setup_logging(level: int = logging.INFO, file: Path | None = None,
                  stream_level: int | None = None, rotate: bool = False) -> None:
    """JSON-логи в stderr (и в файл, если задан). Повторный вызов заменяет обработчики.
    `stream_level` — порог для stderr (харнесс: только предупреждения, ходы — в файл).
    `rotate` — лог живого бота: новый файл каждую полночь, хранится 90 файлов, старые удаляются
    обработчиком (срок C08); лог прогона харнесса — один файл в папке прогона."""
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    stream = logging.StreamHandler(sys.stderr)
    stream.setLevel(stream_level or level)
    handlers: list[logging.Handler] = [stream]
    if file is not None:
        handlers.append(
            logging.handlers.TimedRotatingFileHandler(file, when="midnight", backupCount=RETENTION_DAYS,
                                                      encoding="utf-8")
            if rotate else logging.FileHandler(file, encoding="utf-8"))
    for h in handlers:
        h.setFormatter(JsonFormatter())
        h.addFilter(TraceIdFilter())
        root.addHandler(h)
    root.setLevel(level)
    for noisy in ("httpx", "httpcore", "openai", "aiogram.event", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def turn_summary(resp: Response) -> dict[str, Any]:
    """Итог хода для лога и метаданных трейса — одни и те же поля, по ним считается дашборд
    (harness/dashboard.py): путь с решениями, время узлов, токены, стоимость, обрыв дедлайном."""
    u = resp.llm
    return {
        "kind": str(resp.kind), "reason": resp.reason,
        "path": [f"{s.node}:{s.decision}" if s.decision else s.node for s in resp.steps],
        "steps": len(resp.steps), "latency_ms": resp.latency_ms,
        "step_ms": [[s.node, s.duration_ms] for s in resp.steps],
        "llm_calls": u.calls, "prompt_tokens": u.prompt_tokens,
        "completion_tokens": u.completion_tokens, "llm_latency_ms": round(u.latency_ms, 1),
        "cost_rub": u.cost_rub,
        "cost_unknown_calls": u.cost_unknown_calls,          # вызовы LLM без данных о токенах
        "cost_rub_max": u.cost_rub_max,                      # оценка сверху с учётом таких вызовов
        "errors": [s.node for s in resp.steps if s.error],
        # попытки инструментов (п. 2 ревью): {"retrieve": {"attempts": 2, "failed": 1}, ...}
        "tool_attempts": tool_attempts(resp),
        # SLI «обрыв по дедлайну» (3.5): флаг ставит deadline.bounded()/клиент LLM при обрыве
        "deadline_hit": resp.deadline_hit,
        # метрики состояния и контекста (design doc 6, 9.3): только числа и id, без текстов
        "state": state_summary(resp),
    }


def state_summary(resp: Response) -> dict[str, Any]:
    """Состояние и контекст хода по выходам узлов — для метрик состояния на дашборде:
    счётчик уточнений до и после (`final`), что бюджет промпта отрезал (`generate`), сколько
    фрагментов ушло в промпт и сколько из них слабые — ниже порога опоры `min_score`
    (`evidence_gate`, `retrieve`), какие процитированы и на каком месте по рангу (`validate`).
    Поля есть, только если узел был на пути хода."""
    out: dict[str, Any] = {}
    by_node = {s.node: (s.output or {}) for s in resp.steps}
    if (fin := by_node.get("final")) and "state_after" in fin:
        out["clar_before"] = (fin.get("state_before") or {}).get("clarifications")
        out["clar_after"] = fin["state_after"].get("clarifications")
        out["chain"] = fin["state_after"].get("chain")
    gate, gen = by_node.get("evidence_gate"), by_node.get("generate")
    if gate is not None and gen is not None and "kept" in gate:
        dropped = gen.get("dropped_fragments") or []
        in_prompt = [c for c in gate["kept"] if c not in dropped]
        scores = {c["id"]: c["score"] for c in (by_node.get("retrieve") or {}).get("chunks", [])}
        min_score = gate.get("min_score")
        out["fragments"] = len(in_prompt)
        out["weak_fragments"] = sum(1 for c in in_prompt
                                    if min_score is not None and scores.get(c, 1.0) < min_score)
        out["dropped_fragments"] = len(dropped)
        out["dropped_history"] = int(gen.get("dropped_history") or 0)
        cited = (by_node.get("validate") or {}).get("cited")
        if cited is not None:
            out["cited"] = len(cited)
            out["cited_in_prompt"] = sum(1 for c in cited if c in in_prompt)
            ranks = [in_prompt.index(c) + 1 for c in cited if c in in_prompt]
            out["best_cited_rank"] = min(ranks) if ranks else None
    return out


def tool_attempts(resp: Response) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for st in resp.steps:
        for a in (st.output or {}).get("attempts", []):
            t = out.setdefault(a["tool"], {"attempts": 0, "failed": 0})
            t["attempts"] += 1
            t["failed"] += not a["ok"]
    return out


def log_turn(resp: Response, channel: str, name: str = "turn") -> None:
    """Событие `turn` — итог хода без текста сообщения и ответа. `turn` в записи — вид хода:
    turn (сообщение) или действие с черновиком (handoff_confirm, …)."""
    level = logging.ERROR if resp.reason == "internal_error" else (
        logging.WARNING if str(resp.kind) == "fallback" else logging.INFO)
    turn_logger.log(
        level, "turn", extra={
            "event": "turn", "turn": name, "trace_id": resp.trace_id, "channel": channel,
            "session": hash_id(resp.session_id), **turn_summary(resp),
            "sources": [s.doc_id for s in resp.sources],
        })
