"""Единая точка входа: `await Bot.respond(session_id, message) -> Response`.

Её вызывают и Telegram-обработчик, и харнесс — поэтому прогоны на наборе и живой бот идут
одним и тем же путём (требование КТ3: «один вход»).
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from collections import defaultdict

from polybot import deadline, texts
from polybot.clients.domain import DomainClassifierService, DomainService
from polybot.clients.handoff import HandoffRequest, HandoffTicket, HandoffTool, MemoryHandoff
from polybot.clients.llm import LLMClient, OpenAICompatibleLLM
from polybot.clients.retriever import NullRetriever, Retriever
from polybot.graph_config import build_graph
from polybot.pipeline.context import Context, Services
from polybot.pipeline.graph import Graph
from polybot.pipeline.orchestrator import Orchestrator
from polybot.privacy import mask_pii, safe_error
from polybot.errors import ToolError, ToolErrorKind
from polybot.schemas import LLMUsage, ReplyKind, Response, SessionState, StepRecord, Turn
from polybot.settings import Settings
from polybot.logs import log_turn, trace_scope
from polybot.tracing import build_tracer

logger = logging.getLogger(__name__)

# Ответ на предложение консультанта текстом. Только короткое однозначное «да» или «нет»;
# всё остальное — новое сообщение, а предложение без согласия снимается (C06).
CONSENT_RE = re.compile(
    r"^\W*(да|давайте|передайте|передай|передавайте|согласен|согласна|ок|окей|хорошо)\b[\w\s,.!]{0,25}$", re.I)
DECLINE_RE = re.compile(
    r"^\W*(нет|не надо|не нужно|не передавайте|не передавай|отказываюсь)\b[\w\s,.!]{0,25}$", re.I)
HANDOFF_STATUS_TIMEOUT_S = 0.2
FEEDBACK_RATINGS = ("up", "down")              # M09: 👍 / 👎 под ответом
OPEN = ("offered", "failed")                    # предложение ждёт согласия или повтора
ACTION_LABELS = {"handoff_confirm": "[Сохранить черновик]", "handoff_decline": "[Не нужно]",
                 "handoff_cancel": "[Отменить обращение]"}


def default_retriever(settings: Settings) -> Retriever:
    """Поиск по Qdrant, если индекс собран; иначе пустой поиск с предупреждением."""
    from polybot.retrieval.store import read_manifest

    if not read_manifest(settings.retrieval):
        logger.warning("индекс базы знаний не собран (python -m ingest.build_index): поиск пустой")
        return NullRetriever()
    from polybot.clients.qdrant_retriever import QdrantRetriever

    return QdrantRetriever(settings.retrieval)


class SessionStore:
    """Состояние чатов в памяти (тесты, харнесс). Для Telegram — polybot.storage.SQLiteSessionStore."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}

    def get(self, session_id: str) -> SessionState:
        return self._sessions.setdefault(session_id, SessionState(session_id=session_id))

    def save(self, state: SessionState) -> None:
        self._sessions[state.session_id] = state


class Bot:
    def __init__(
        self,
        settings: Settings,
        services: Services,
        graph: Graph | None = None,
        store: SessionStore | None = None,
    ):
        self.settings = settings
        self.services = services
        self.graph = graph or build_graph()
        self.orchestrator = Orchestrator(self.graph, max_steps=settings.limits.max_steps)
        self.store = store or SessionStore()
        self.channel = "local"              # telegram | harness — поле `channel` в логе хода
        if services.handoff is None:
            services.handoff = MemoryHandoff()
        # Два сообщения одного чата подряд не должны обрабатываться одновременно:
        # оба прочитали бы одно состояние, и второе затёрло бы первое.
        self._locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    def busy_sessions(self) -> set[str]:
        """Чаты, у которых сейчас идёт ход (захвачена очередь чата)."""
        return {sid for sid, lock in self._locks.items() if lock.locked()}

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        llm: LLMClient | None = None,
        retriever: Retriever | None = None,
        domain: DomainService | None = None,
        store: SessionStore | None = None,
        handoff: HandoffTool | None = None,
    ) -> Bot:
        settings = settings or Settings()
        services = Services(
            domain=domain or DomainClassifierService(settings.domain_classifier_dir),
            llm=llm or OpenAICompatibleLLM(settings.llm),
            retriever=retriever or default_retriever(settings),
            handoff=handoff,
            tracer=build_tracer(settings.tracing),
        )
        return cls(settings, services, store=store)

    async def warm_up(self) -> None:
        """Загрузка моделей и словарей до первого пользователя (ревью п. 9): иначе морфология,
        классификатор и эмбеддинги грузятся внутри первого хода и раздувают его задержку,
        а логи библиотек получают чужой trace_id. Прогрев — под своим trace_id `warmup`."""
        t0 = time.perf_counter()
        with trace_scope("warmup"):
            mask_pii("Иванов Иван Петрович прогрев")
            from polybot.nodes.rag import load_prompt, prompt_name

            text, version = load_prompt(self.settings.prompt_file)     # версия промпта → Langfuse
            self.services.tracer.prompt(prompt_name(self.settings.prompt_file), text, version)
            try:
                self.services.domain.predict("прогрев")
            except Exception:
                logger.exception("прогрев классификатора домена не удался")
            try:
                from polybot.retrieval.query import build_query

                await self.services.retriever.search(build_query(["прогрев"]), 1)
            except Exception:
                logger.exception("прогрев поиска не удался")
            logger.info("прогрев завершён", extra={"event": "warmup",
                                                    "ms": round((time.perf_counter() - t0) * 1000, 1)})

    def new_problem(self, session_id: str) -> None:
        """Сбрасывает состояние текущей проблемы."""
        state = self.store.get(session_id)
        state.new_problem()
        self.store.save(state)

    async def solve_problem(self, session_id: str, trace_id: str) -> bool:
        async with self._locks[session_id]:
            mark_solved = getattr(self.store, "mark_solved", None)
            if mark_solved is None:
                self.new_problem(session_id)
                return True
            return mark_solved(self.store.get(session_id), trace_id)

    async def new_question(self, session_id: str, trace_id: str) -> bool:
        """Кнопка «Новый вопрос» под уточнением: то же, что /new, но только если уточнение
        относится к текущей проблеме — старая кнопка не сбрасывает уже начатый новый вопрос.
        Решённой проблема не считается: в solved_events ничего не пишется."""
        async with self._locks[session_id]:
            state = self.store.get(session_id)
            is_current = getattr(self.store, "is_current_problem_turn", None)
            if is_current is not None and not is_current(state, trace_id):
                return False
            state.new_problem()
            self.store.save(state)
            return True

    async def mark_repeated_problem(self, session_id: str, trace_id: str) -> bool:
        async with self._locks[session_id]:
            mark_repeated = getattr(self.store, "mark_repeated", None)
            return mark_repeated is not None and mark_repeated(self.store.get(session_id), trace_id)

    def feedback(self, session_id: str, trace_id: str, rating: str) -> bool:
        """Оценка 👍/👎 под содержательным ответом (M09). Повторное нажатие заменяет оценку.
        False — хранилище оценки не пишет (харнесс, тесты в памяти)."""
        if rating not in FEEDBACK_RATINGS:
            raise ValueError(f"неизвестная оценка {rating}")
        log = getattr(self.store, "log_feedback", None)
        if log is None:
            return False
        log(session_id, trace_id, rating)
        # M09 в Langfuse: одна оценка на ход — повторное нажатие заменяет её (тот же score_id)
        self.services.tracer.score(trace_id, "user_feedback", 1.0 if rating == "up" else 0.0)
        return True

    def record_delivery(self, trace_id: str, timings: dict[str, float]) -> None:
        """Доставка ответа в Telegram (шлюз, после `Bot.respond`): событие `delivery` в логе и
        оценки `delivery_*_ms` на трейсе хода — корень трейса к этому моменту уже закрыт.
        Поля — `delivery_timings` в `polybot/telegram_bot.py`."""
        logger.info("delivery", extra={"event": "delivery", "trace_id": trace_id, **timings})
        for name in ("tg_ttft_ms", "tg_e2e_ms", "in_lag_ms", "send_ms"):
            if name in timings:
                self.services.tracer.score(trace_id, f"delivery_{name}", float(timings[name]))

    async def rate_answer(self, session_id: str, trace_id: str, rating: str) -> bool:
        """Кнопка оценки под ответом. «👍 Полезно» ещё и закрывает проблему, как раньше
        «Проблема решена»: граница истории для промпта, запись в solved_events (M15).
        True — проблема закрыта этим нажатием (ответ относится к текущей проблеме).
        «👎 Не помогло» проблему не закрывает; 👎 после 👍 закрытие не отменяет."""
        self.feedback(session_id, trace_id, rating)
        if rating != "up":
            return False
        return await self.solve_problem(session_id, trace_id)

    async def respond(self, session_id: str, message: str,
                      exclude_doc_ids: tuple[str, ...] = (),
                      trace_meta: dict | None = None) -> Response:
        """`trace_meta` — что добавить в трейс Langfuse (харнесс: кейс, класс, прогон; `tags`)."""
        # C08: маскируем один раз на входе — дальше по графу, к LLM, в состояние сессии,
        # журнал и трассы идёт только замаскированный текст.
        message, masked = mask_pii(message)
        trace_id = uuid.uuid4().hex

        async def body() -> Response:
            # C09: общий дедлайн хода считается с получения сообщения, включая очередь чата.
            with deadline.turn(self.settings.limits.turn_deadline_s) as hit:
                resp = await self._respond_locked(trace_id, session_id, message, exclude_doc_ids, masked)
                resp.deadline_hit = hit.value
            return resp

        # Один ход = один трейс; корень открыт до очереди чата, чтобы ожидание тоже было видно.
        return await self._traced(trace_id, session_id, "turn", message, body,
                                  trace_input={"message": message, "pii_masked": dict(masked),
                                               "excluded_docs": list(exclude_doc_ids)},
                                  meta=trace_meta)

    async def _traced(self, trace_id: str, session_id: str, name: str, user_text: str, body,
                      trace_input: dict, meta: dict | None = None) -> Response:
        """Обёртка любого хода: трейс, контекст trace_id для логов, итог хода в трейс, лог и журнал.

        Исключение вне графа (сбой хранилища, ошибка оркестратора на пути fallback, ошибка в
        действии с черновиком) не вылетает наружу: ход завершается fallback с причиной
        `internal_error` и шагом `crash`. Так падение видно в трейсе (уровень ERROR), в событии
        `turn` лога, в журнале и в SLI, а стек — в логе с тем же trace_id."""
        tracer = self.services.tracer
        t0, started = time.perf_counter(), time.time()
        with trace_scope(trace_id), tracer.turn(trace_id, session_id, name, input=trace_input,
                                                 meta=meta) as root:
            try:
                resp = await body()
            except Exception as exc:
                logger.exception("ход упал вне графа", extra={"event": "turn_crash", "turn": name})
                ms = round((time.perf_counter() - t0) * 1000, 2)
                step = StepRecord(node="crash", started_at=started, duration_ms=ms, decision="internal_error",
                                  error=f"{type(exc).__name__}: {safe_error(exc)}")
                resp = Response(trace_id=trace_id, session_id=session_id, kind=ReplyKind.FALLBACK,
                                text=texts.FALLBACK_TOOL, sources=[], steps=[step], latency_ms=ms,
                                llm=LLMUsage(), reason="internal_error", path=["crash"])
            tracer.finish_turn(root, resp)
            self._log(user_text, resp, name)
        return resp

    async def _respond_locked(self, trace_id: str, session_id: str, message: str,
                              exclude_doc_ids: tuple[str, ...], masked) -> Response:
        t0, started = time.perf_counter(), time.time()
        lock = self._locks[session_id]
        # Ожидание очереди чата — живой span: на таймлайне видно, сколько ход простоял до графа.
        # В шаги ответа очередь попадает, только если ожидание оборвал дедлайн.
        step = StepRecord(node="queue", started_at=started)
        tracer = self.services.tracer
        with tracer.step(step) as obs:
            try:
                await deadline.bounded(lock.acquire(), "queue")
                step.decision = "acquired"
            except ToolError:
                step.decision = "queue_timeout"
                step.output = {"deadline_left_s": deadline.left_for_trace()}
            step.duration_ms = round((time.perf_counter() - t0) * 1000, 2)
            step.output["waited_ms"] = step.duration_ms
            tracer.end_step(obs, step)
        if step.decision == "queue_timeout":
            reason = "queue_timeout"
            waited_ms = step.duration_ms
            resp = Response(
                trace_id=trace_id, session_id=session_id, kind=ReplyKind.FALLBACK,
                text=texts.FALLBACK_QUEUE, sources=[], steps=[step], latency_ms=waited_ms,
                llm=LLMUsage(), reason=reason, path=["queue"],
            )
        else:
            try:
                state = self.store.get(session_id)
                stale = self._reset_stale_problem(state)
                problem_started_at = state.problem_started_at
                offer = state.handoff
                if offer is not None and offer.status in OPEN and CONSENT_RE.match(message):
                    resp = await self._handoff(trace_id, session_id, "handoff_confirm", message)
                elif offer is not None and offer.status in OPEN and DECLINE_RE.match(message):
                    resp = await self._handoff(trace_id, session_id, "handoff_decline", message)
                else:
                    expired = offer.offer_id if offer is not None and offer.status in OPEN else None
                    resp = await self._respond(trace_id, session_id, message, exclude_doc_ids,
                                               dict(masked), expired, stale)
            finally:
                lock.release()
            resp.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            resp.problem_started_at = problem_started_at
        return resp

    def _reset_stale_problem(self, state: SessionState) -> StepRecord | None:
        """Сбрасывает незакрытую проблему, по которой пользователь молчит дольше
        `limits.problem_ttl_s`: новое сообщение через сутки — новый вопрос, а не ответ на старое
        уточнение. Сброс сохраняется сразу; шаг `problem_reset` попадает в путь и трейс хода."""
        ttl = self.settings.limits.problem_ttl_s
        last = state.last_activity
        if ttl <= 0 or not state.problem_open or last is None:
            return None
        idle_s = time.time() - last
        if idle_s < ttl:
            return None
        step = StepRecord(node="problem_reset", started_at=time.time(), decision="stale",
                          output={"idle_h": round(idle_s / 3600, 1), "chain_len": len(state.chain),
                                  "clarifications": state.clarifications,
                                  "had_handoff": state.handoff is not None})
        state.new_problem()
        self.store.save(state)
        return step

    def _log(self, message: str, resp: Response, name: str = "turn") -> None:
        log_turn(resp, self.channel, name)
        log = getattr(self.store, "log_turn", None)
        if log is not None:
            try:
                log(message, resp)
            except Exception:                      # журнал не должен ломать ответ
                logger.exception("не удалось записать ход в журнал", extra={"event": "journal_failed"})

    async def _respond(self, trace_id: str, session_id: str, message: str,
                       exclude_doc_ids: tuple[str, ...], pii_masked: dict[str, int],
                       expired_offer: str | None = None,
                       stale_reset: StepRecord | None = None) -> Response:
        t0 = time.perf_counter()
        state = self.store.get(session_id)
        if expired_offer:
            state.handoff = None
        ctx = Context(
            trace_id=trace_id,
            message=message,
            session=state,
            settings=self.settings,
            services=self.services,
            exclude_doc_ids=tuple(exclude_doc_ids),
            pii_masked=pii_masked,
        )
        if stale_reset is not None:
            ctx.steps.append(stale_reset)
        if expired_offer:
            ctx.steps.append(StepRecord(node="handoff_offer", started_at=time.time(), decision="expired",
                                        output={"offer_id": expired_offer, "consent": False}))
        await self.orchestrator.run(ctx)
        self.store.save(state)
        kind = ctx.reply_kind or ReplyKind.FALLBACK
        offer = state.handoff if kind is ReplyKind.HANDOFF else None
        return Response(
            trace_id=ctx.trace_id,
            session_id=session_id,
            kind=ctx.reply_kind or ReplyKind.FALLBACK,
            text=ctx.reply_text,
            sources=ctx.sources,
            steps=ctx.steps,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            llm=ctx.llm_usage,
            reason=ctx.reason,
            path=ctx.path,
            handoff_offer_id=offer.offer_id if offer else None,
            actions=(["handoff_confirm", "handoff_decline"] if kind is ReplyKind.HANDOFF
                     else ["feedback_up", "feedback_down"] if kind is ReplyKind.ANSWER
                     else ["new_question"] if kind is ReplyKind.CLARIFY else []),
        )

    # ---------------------------------------------------------------- передача консультанту (C06)
    async def refresh_handoff_offer(self, session_id: str) -> Response | None:
        """Показывает актуальное предложение по старой кнопке без ID."""
        async with self._locks[session_id]:
            offer = self.store.get(session_id).handoff
            if offer is None or offer.status not in OPEN:
                return None
            return Response(
                trace_id=uuid.uuid4().hex, session_id=session_id, kind=ReplyKind.HANDOFF,
                text=f"{texts.HANDOFF} {texts.HANDOFF_TAIL}", sources=[], steps=[],
                latency_ms=0.0, llm=LLMUsage(), actions=["handoff_confirm", "handoff_decline"],
                handoff_offer_id=offer.offer_id,
            )

    async def handoff_action(self, session_id: str, action: str, *, offer_id: str | None = None) -> Response:
        """Кнопка или сценарий: handoff_confirm (согласие, повтор), handoff_decline, handoff_cancel."""
        if action not in ACTION_LABELS:
            raise ValueError(f"неизвестное действие {action}")
        trace_id = uuid.uuid4().hex

        async def body() -> Response:
            async with self._locks[session_id]:
                return await self._handoff(trace_id, session_id, action, ACTION_LABELS[action],
                                           offer_id=offer_id)

        return await self._traced(trace_id, session_id, action, ACTION_LABELS[action], body,
                                  trace_input={"message": ACTION_LABELS[action], "offer_id": offer_id})

    async def _handoff(self, trace_id: str, session_id: str, action: str, user_text: str, *,
                       offer_id: str | None = None) -> Response:
        """Действие с черновиком — живой span на всё время вызова инструмента."""
        tracer = self.services.tracer
        placeholder = StepRecord(node=action, started_at=time.time())
        with tracer.step(placeholder) as obs:
            resp = await self._handoff_impl(trace_id, session_id, action, user_text, offer_id=offer_id)
            tracer.end_step(obs, resp.steps[0] if resp.steps else placeholder)
        return resp

    async def _handoff_impl(self, trace_id: str, session_id: str, action: str, user_text: str, *,
                            offer_id: str | None = None) -> Response:
        t0, started = time.perf_counter(), time.time()
        state = self.store.get(session_id)
        offer, tool = state.handoff, self.services.handoff
        if offer_id is not None and (offer is None or offer_id != offer.offer_id):
            return Response(
                trace_id=trace_id, session_id=session_id, kind=ReplyKind.HANDOFF,
                text=texts.HANDOFF_STALE, sources=[], steps=[], latency_ms=0.0, llm=LLMUsage(),
                reason="handoff_stale", path=[action],
            )
        timeout = min(self.settings.handoff.timeout_s, deadline.remaining())
        out: dict = {"offer_id": offer and offer.offer_id, "status_before": offer and offer.status}
        error = None
        attempt_result = None
        actions: list[str] = []
        if action == "handoff_decline":
            if offer is not None and offer.status in OPEN:
                state.handoff, reason, text = None, "handoff_declined", texts.HANDOFF_DECLINED
            else:
                reason, text = "handoff_nothing", texts.HANDOFF_NOTHING
        elif action == "handoff_confirm":
            if offer is not None and offer.status == "sent":            # двойное нажатие
                reason, text = "handoff_duplicate", texts.HANDOFF_SENT.format(ticket=offer.ticket_id)
            elif offer is None or offer.status not in OPEN:
                reason, text = "handoff_nothing", texts.HANDOFF_NOTHING
            else:
                req = HandoffRequest(offer.offer_id, session_id, offer.reason, offer.messages)
                ticket = None
                try:
                    ticket = await asyncio.wait_for(tool.create(req), timeout)
                except (ToolError, TimeoutError) as exc:
                    kind = exc.kind if isinstance(exc, ToolError) else ToolErrorKind.TIMEOUT
                    if kind == ToolErrorKind.TIMEOUT:
                        ticket = await self._lookup_handoff_after_timeout(session_id, offer.offer_id)
                    if ticket is None:
                        timed_out = kind == ToolErrorKind.TIMEOUT
                        attempt_result = "timeout_unconfirmed" if timed_out else "failed"
                        offer.status, reason = "failed", f"handoff_{kind}"
                        text = texts.HANDOFF_TIMEOUT if timed_out else texts.HANDOFF_FAILED
                        error, actions = str(exc) or kind, ["handoff_confirm", "handoff_decline"]
                    else:
                        out["confirmed_after_timeout"] = True
                if ticket is not None:
                    if ticket.status == "cancelled":
                        offer.status, offer.ticket_id = "cancelled", ticket.ticket_id
                        reason = "handoff_cancelled"
                        text = texts.HANDOFF_CANCELLED.format(ticket=ticket.ticket_id)
                        attempt_result = "cancelled"
                    else:
                        offer.status, offer.ticket_id = "sent", ticket.ticket_id
                        reason = "handoff_duplicate" if ticket.duplicate else "handoff_sent"
                        text = texts.HANDOFF_SENT.format(ticket=ticket.ticket_id)
                        attempt_result = "saved"
                    out["ticket_id"] = ticket.ticket_id
        else:                                                            # handoff_cancel
            if offer is None or offer.status != "sent":
                reason, text = "handoff_nothing", texts.HANDOFF_NOTHING
            else:
                try:
                    await asyncio.wait_for(tool.cancel(offer.ticket_id), timeout)
                    offer.status, reason = "cancelled", "handoff_cancelled"
                    text = texts.HANDOFF_CANCELLED.format(ticket=offer.ticket_id)
                except (ToolError, asyncio.TimeoutError) as exc:
                    kind = exc.kind if isinstance(exc, ToolError) else ToolErrorKind.TIMEOUT
                    reason, text = f"handoff_cancel_{kind}", texts.HANDOFF_CANCEL_FAILED.format(ticket=offer.ticket_id)
                    error = str(exc) or kind
        state.history.append(Turn(role="user", text=user_text))
        state.history.append(Turn(role="assistant", text=text, kind=ReplyKind.HANDOFF))
        state.close_problem()                    # действия с передачей — про закрытую проблему
        self.store.save(state)
        out.update(status_after=state.handoff and state.handoff.status, reason=reason)
        step = StepRecord(node=action, started_at=started, duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                          decision=reason, input={"text": user_text}, output=out, error=error)
        return Response(trace_id=trace_id, session_id=session_id, kind=ReplyKind.HANDOFF, text=text,
                        sources=[], steps=[step], latency_ms=step.duration_ms, llm=LLMUsage(), reason=reason,
                        path=[action], actions=actions, handoff_offer_id=offer.offer_id if offer else None,
                        handoff_attempt_result=attempt_result)

    async def _lookup_handoff_after_timeout(self, session_id: str, offer_id: str) -> HandoffTicket | None:
        timeout = min(HANDOFF_STATUS_TIMEOUT_S, deadline.remaining())
        if timeout <= 0:
            return None
        try:
            return await asyncio.wait_for(self.services.handoff.lookup(session_id, offer_id), timeout)
        except (ToolError, TimeoutError):
            return None
