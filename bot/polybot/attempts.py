"""Попытки вызова инструментов внутри шага (ревью п. 2: ретраи не должны быть невидимыми).

Повторы поиска и LLM живут в клиентах; без этого модуля в шаге и трейсе видна только итоговая
удача или ошибка, а упавшие первые попытки, их время и токены теряются. Клиент отмечает
каждую попытку `record(...)`, `BaseNode.execute` собирает их в `StepRecord.output["attempts"]`
(значит — в трейс Langfuse и `traces.jsonl`), а `turn_summary` выносит число повторов в лог и
метаданные трейса, откуда их берёт дашборд.

Сборщик — contextvar со списком: `asyncio.wait_for` запускает вызов в новой задаче с копией
контекста, но список тот же объект, поэтому записи доходят до шага.
"""
from __future__ import annotations

import contextvars
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

_current: contextvars.ContextVar[list[dict[str, Any]] | None] = contextvars.ContextVar("attempts", default=None)


@contextmanager
def collect() -> Iterator[list[dict[str, Any]]]:
    items: list[dict[str, Any]] = []
    token = _current.set(items)
    try:
        yield items
    finally:
        _current.reset(token)


def current() -> list[dict[str, Any]]:
    return _current.get() or []


def record(tool: str, attempt: int, ok: bool, latency_ms: float, kind: str | None = None,
           prompt_tokens: int = 0, completion_tokens: int = 0, tokens_known: bool = True) -> None:
    """`tokens_known=False` — провайдер не вернул число токенов, а запрос мог быть обработан
    (тайм-аут, обрыв соединения, 5xx): стоимость такой попытки неизвестна, а не нулевая."""
    items = _current.get()
    if items is not None:
        items.append({"tool": tool, "attempt": attempt, "ok": ok, "kind": kind,
                      "latency_ms": round(latency_ms, 1), "prompt_tokens": prompt_tokens,
                      "completion_tokens": completion_tokens, "tokens_known": tokens_known})
