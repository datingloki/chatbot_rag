"""Типы данных, которыми обмениваются узлы, бот и харнесс."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ReplyKind(StrEnum):
    """Что бот отправил пользователю. Используется в метриках (доля отказов, уточнений, передач)."""

    ANSWER = "answer"          # содержательный ответ с источником
    CLARIFY = "clarify"        # уточняющий вопрос (считается в лимит C04)
    REFUSE = "refuse"          # вне домена или контракта (C05)
    HANDOFF = "handoff"        # предложение консультанта (C06)
    REJECT = "reject"          # вход не принят (C01)
    FALLBACK = "fallback"      # сбой инструмента / неподтверждённый ответ / исчерпан бюджет (C09)


class PendingClarification(StrEnum):
    DOMAIN = "domain"          # спросили, относится ли вопрос к 1С:Полиграфии
    QUESTION = "question"      # вопрос в домене, но неполный


@dataclass
class Chunk:
    """Фрагмент базы знаний, найденный поиском."""

    chunk_id: str
    text: str
    title: str
    url: str
    score: float
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Source:
    title: str
    url: str
    doc_id: str = ""           # faq:… | manual:… | omnidesk:… — для проверки источника в харнессе


@dataclass
class Turn:
    role: str                  # "user" | "assistant"
    text: str
    kind: ReplyKind | None = None
    ts: float = field(default_factory=time.time)


@dataclass
class HandoffOffer:
    """Предложение передать обращение консультанту (C06) и его судьба.

    Создаётся, когда бот предложил консультанта. `offer_id` — ключ от дублей: повтор после
    сбоя и двойное нажатие отправляют то же предложение, а не новое. Статусы: `offered` —
    ждём согласия; `failed` — согласие было, инструмент передачи не ответил, можно повторить;
    `sent` — черновик сохранён, есть номер; `cancelled` — отменён после сохранения.
    """

    offer_id: str
    reason: str | None
    messages: list[str]
    status: str = "offered"
    ticket_id: str | None = None
    created_at: float = field(default_factory=time.time)


@dataclass
class SessionState:
    """Состояние одного чата. На этапе 0 живёт в памяти, на этапе 2 — в SQLite.

    - `history` — эпизодическая память: все реплики чата;
    - `chain` — сообщения пользователя текущей цепочки уточнений: исходный вопрос + ответы
      на уточнения. По ним заново определяется домен и строится поисковый запрос;
    - `clarifications` — сколько уточнений уже отправлено по текущей проблеме (лимит C04);
    - `problem_started_at` — когда началась текущая проблема. В промпт идут только реплики
      после этой отметки (`problem_history`): после /new, «Проблема решена» или передачи
      консультанту старая проблема не влияет на ответ по новой. В `history` реплики остаются.
      Незакрытая проблема без реплик дольше `limits.problem_ttl_s` (сутки) сбрасывается так же.
    """

    session_id: str
    history: list[Turn] = field(default_factory=list)
    chain: list[str] = field(default_factory=list)
    clarifications: int = 0
    pending: PendingClarification | None = None
    handoff: HandoffOffer | None = None
    problem_started_at: float = 0.0

    @property
    def problem_history(self) -> list[Turn]:
        """Реплики текущей проблемы — то, что можно показывать модели."""
        return [t for t in self.history if t.ts > self.problem_started_at]

    @property
    def problem_open(self) -> bool:
        """Есть ли незакрытая проблема: цепочка уточнений, ожидание ответа или предложение консультанта."""
        return bool(self.chain or self.pending or self.clarifications or self.handoff)

    @property
    def last_activity(self) -> float | None:
        """Время последней реплики текущей проблемы; None — реплик ещё нет."""
        turns = self.problem_history
        return turns[-1].ts if turns else None

    def close_problem(self) -> None:
        """Отметка «здесь проблема закончилась»: всё, что записано до неё, в промпт не идёт."""
        self.problem_started_at = time.time()

    def new_problem(self) -> None:
        """«Проблема решена», /new или передача консультанту: счётчик и цепочка сбрасываются."""
        self.close_problem()
        self.chain = []
        self.clarifications = 0
        self.pending = None
        self.handoff = None


@dataclass
class StepRecord:
    """Запись об одном шаге графа. Эти поля на КТ4 становятся span'ом в Langfuse."""

    node: str
    started_at: float
    duration_ms: float = 0.0
    decision: str | None = None
    input: dict[str, Any] = field(default_factory=dict)
    output: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class LLMUsage:
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0
    latency_ms: float = 0.0
    cost_rub: float = 0.0              # известная часть: по токенам из ответов API
    # Попытки без данных о токенах (тайм-аут, 5xx): их стоимость не 0, а неизвестна.
    # cost_rub_max — оценка сверху: известное + такие попытки по оценке промпта и max_tokens.
    cost_unknown_calls: int = 0
    cost_rub_max: float = 0.0


@dataclass
class Response:
    """Результат одного хода. Один и тот же для Telegram и харнесса."""

    trace_id: str
    session_id: str
    kind: ReplyKind
    text: str
    sources: list[Source]
    steps: list[StepRecord]
    latency_ms: float
    llm: LLMUsage
    reason: str | None = None          # почему именно этот ответ: out_of_domain, retrieval_error, ...
    path: list[str] = field(default_factory=list)
    # Что пользователь может сделать дальше: Telegram рисует по этому кнопки, харнесс не смотрит.
    # handoff_confirm | handoff_decline | solved
    actions: list[str] = field(default_factory=list)
    handoff_offer_id: str | None = None
    handoff_attempt_result: str | None = None
    problem_started_at: float | None = None
    deadline_hit: bool = False         # дедлайн хода оборвал очередь или инструмент (SLI 3.5)
