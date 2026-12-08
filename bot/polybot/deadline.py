"""Бюджет обработки текстового сообщения (C09, design doc 3.2).
По умолчанию 25 с на очередь чата и инструментальные вызовы.

`Bot.respond` задаёт время обработки сообщения. Ожидание блокировки чата ограничено
этим же дедлайном. Клиенты и узлы используют `remaining()`:
- поиск: попытка — min(timeout_s, остаток), повтор — только если полная попытка ещё помещается;
- LLM: попытка — min(timeout_s, остаток), повтор — только если остаётся ≥ `min_retry_s`;
- узлы `retrieve` и `generate` дополнительно обрывают вызов по остатку (страховка для любых
  реализаций клиента) и уходят в fallback.

ContextVar, а не аргумент: дедлайн виден клиентам без изменения их протоколов, а ходы разных
чатов (разные asyncio-задачи) друг другу не мешают.
"""
from __future__ import annotations

import asyncio
import contextvars
import math
import time
from collections.abc import Awaitable, Iterator
from contextlib import contextmanager
from typing import TypeVar

T = TypeVar("T")

_deadline: contextvars.ContextVar[float | None] = contextvars.ContextVar("turn_deadline", default=None)


class Hit:
    """Сработал ли дедлайн хода: инструмент или очередь оборваны из-за того, что время хода
    кончилось (SLI «обрыв по дедлайну», 3.5). Отмечает `bounded()` и клиент LLM; читает Bot."""

    def __init__(self) -> None:
        self.value = False


_hit: contextvars.ContextVar[Hit | None] = contextvars.ContextVar("deadline_hit", default=None)


def mark_hit() -> None:
    h = _hit.get()
    if h is not None:
        h.value = True


@contextmanager
def turn(seconds: float | None) -> Iterator[Hit]:
    """Дедлайн на время блока. Вложенный блок не продлевает внешний дедлайн и отмечает
    обрыв в том же объекте `Hit`, что и внешний."""
    outer = _deadline.get()
    new = None if seconds is None else time.monotonic() + seconds
    if outer is not None and (new is None or outer < new):
        new = outer
    hit = _hit.get() or Hit()
    token, htoken = _deadline.set(new), _hit.set(hit)
    try:
        yield hit
    finally:
        _deadline.reset(token)
        _hit.reset(htoken)


def remaining() -> float:
    """Сколько секунд осталось до дедлайна хода; бесконечность, если дедлайна нет."""
    d = _deadline.get()
    return math.inf if d is None else d - time.monotonic()


def left_for_trace() -> float | None:
    """Остаток до дедлайна для трассы при сбое инструмента: ≈ 0 — ход оборван дедлайном
    (SLI «обрыв по дедлайну», design doc 3.5); None — дедлайна нет (тесты без Bot.respond)."""
    left = remaining()
    return None if math.isinf(left) else round(max(left, 0.0), 2)


async def bounded(aw: Awaitable[T], tool: str) -> T:
    """Обрывает вызов инструмента по остатку дедлайна хода: `ToolError(tool, timeout)`."""
    from polybot.errors import ToolError, ToolErrorKind

    left = remaining()
    if left <= 0:
        if hasattr(aw, "close"):
            aw.close()                                  # корутину так и не запустили
        mark_hit()
        raise ToolError(tool, ToolErrorKind.TIMEOUT, "дедлайн хода истёк")
    if math.isinf(left):
        return await aw
    try:
        return await asyncio.wait_for(aw, timeout=left)
    except TimeoutError as exc:
        mark_hit()
        raise ToolError(tool, ToolErrorKind.TIMEOUT, "дедлайн хода истёк") from exc
