"""Трейсинг Langfuse (design doc 9): один ход = один трейс с иерархией шагов.

Настоящий Langfuse не нужен: `FakeLangfuse` повторяет нужную часть API SDK v3
(`start_as_current_observation`, `update_current_trace`, `create_score`, `flush`) и
запоминает дерево observation.
"""
from __future__ import annotations

import asyncio
import contextvars
from contextlib import contextmanager

from polybot.clients.llm import ScriptedLLM
from polybot.errors import ToolError, ToolErrorKind
from polybot.schemas import ReplyKind
from polybot.settings import Settings, TracingSettings
from polybot.tracing import LangfuseTracer, NullTracer, build_tracer, hash_id

from tests.conftest import CHUNK, ask, make_bot, reply

_current: contextvars.ContextVar = contextvars.ContextVar("fake_obs", default=None)


class FakeObs:
    def __init__(self, kwargs, parent):
        self.name = kwargs["name"]
        self.as_type = kwargs.get("as_type", "span")
        self.trace_id = (kwargs.get("trace_context") or {}).get("trace_id") or (parent and parent.trace_id)
        self.parent = parent
        self.fields = dict(kwargs)
        self.children: list[FakeObs] = []
        self.closed = False
        if parent:
            parent.children.append(self)

    def update(self, **fields):
        self.fields.update(fields)


class FakeLangfuse:
    def __init__(self, fail_on: str | None = None):
        self.roots: list[FakeObs] = []
        self.traces: dict[str, dict] = {}
        self.scores: list[dict] = []
        self.flushed = 0
        self.fail_on = fail_on

    @contextmanager
    def start_as_current_observation(self, **kwargs):
        if kwargs["name"] == self.fail_on:
            raise RuntimeError("langfuse недоступен")
        obs = FakeObs(kwargs, _current.get())
        if obs.parent is None:
            self.roots.append(obs)
        token = _current.set(obs)
        try:
            yield obs
        finally:
            obs.closed = True
            _current.reset(token)

    def update_current_trace(self, **fields):
        obs = _current.get()
        t = self.traces.setdefault(obs.trace_id, {"tags": []})
        tags = fields.pop("tags", None) or []
        t["tags"] = tags                     # как в Langfuse: список заменяется целиком
        t.update({k: v for k, v in fields.items() if v is not None})

    def create_score(self, **kwargs):
        self.scores.append(kwargs)

    def flush(self):
        self.flushed += 1


def traced_bot(llm, fake=None, **kw):
    bot = make_bot(llm=llm, **kw)
    fake = fake or FakeLangfuse()
    bot.services.tracer = LangfuseTracer(TracingSettings(), client=fake)
    return bot, fake


def walk(obs):
    yield obs
    for c in obs.children:
        yield from walk(c)


def test_one_turn_is_one_trace_with_node_hierarchy():
    llm = ScriptedLLM(reply("answer", "Замените материал на закладке «Материалы».", [CHUNK.chunk_id]))
    bot, fake = traced_bot(llm)
    r = ask(bot, "Как заменить материал в заказе? мой телефон +7 999 123-45-67")

    assert len(fake.roots) == 1
    root = fake.roots[0]
    assert root.name == "turn" and root.trace_id == r.trace_id        # id трейса = id хода
    # очередь чата — живой span до графа, затем по span'у на узел в порядке пути
    assert [c.name for c in root.children] == ["queue", *r.path]
    assert root.children[0].fields["metadata"]["decision"] == "acquired"
    assert all(o.closed for o in walk(root))
    # вход — уже замаскированный текст (C08)
    assert "999" not in root.fields["input"]["message"] and root.fields["input"]["pii_masked"]
    assert root.fields["output"]["kind"] == "answer" and root.fields["output"]["reason"] == "grounded_answer"

    by_name = {o.name: o for o in root.children}
    assert by_name["retrieve"].as_type == "retriever"
    got = by_name["retrieve"].fields["output"]["chunks"][0]
    assert got["id"] == CHUNK.chunk_id and got["text"] == CHUNK.text  # что вернул инструмент
    assert by_name["domain"].fields["metadata"]["decision"] == "in"
    final = by_name["final"].fields["output"]
    assert final["state_before"]["clarifications"] == 0 and "state_after" in final

    gen = by_name["generate"].children[0]                             # LLM — под generate
    assert gen.as_type == "generation" and gen.name == "llm"
    assert gen.fields["input"] == llm.calls[0]                        # с каким промптом вызвана
    assert gen.fields["model"] == "scripted"
    assert gen.fields["metadata"]["prompt_version"].startswith("generate_v1@")
    assert gen.fields["usage_details"] == {"input": 0, "output": 0} and "cost_details" in gen.fields
    assert gen.fields["output"].startswith("{")                       # сырой ответ модели

    t = fake.traces[r.trace_id]
    assert t["session_id"] == hash_id("s1") and t["session_id"] != "s1"
    assert "kind:answer" in t["tags"] and "reason:grounded_answer" in t["tags"]


def test_harness_tags_survive_turn_result():
    llm = ScriptedLLM(reply("answer", "Ответ.", [CHUNK.chunk_id]))
    bot, fake = traced_bot(llm)
    r = asyncio.run(bot.respond("D0001#r0", "Как заменить материал в заказе?",
                                trace_meta={"case_id": "D0001#r0", "tags": ["harness", "run_x"]}))
    assert fake.traces[r.trace_id]["tags"] == ["harness", "run_x", "kind:answer", "reason:grounded_answer"]


def test_llm_error_marks_generation_and_turn():
    llm = ScriptedLLM(ToolError("llm", ToolErrorKind.UNAVAILABLE, "503"),
                      ToolError("llm", ToolErrorKind.UNAVAILABLE, "503"))
    bot, fake = traced_bot(llm)
    r = ask(bot, "Как заменить материал в заказе?")
    assert r.kind is ReplyKind.FALLBACK
    root = fake.roots[0]
    gen = next(o for o in walk(root) if o.name == "llm")
    assert gen.fields["level"] == "ERROR" and "llm_unavailable" in gen.fields["status_message"]
    assert root.fields["level"] == "WARNING" and root.fields["status_message"] == "llm_unavailable"


def test_handoff_button_is_its_own_trace_and_feedback_is_a_score():
    llm = ScriptedLLM(reply("handoff", "Это вопрос по вашей базе."),
                      reply("answer", "Ответ.", [CHUNK.chunk_id]))
    bot, fake = traced_bot(llm)
    r1 = ask(bot, "Как заменить материал в заказе?")
    assert r1.kind is ReplyKind.HANDOFF
    r2 = asyncio.run(bot.handoff_action("s1", "handoff_confirm", offer_id=r1.handoff_offer_id))
    assert len(fake.roots) == 2 and fake.roots[1].trace_id == r2.trace_id != r1.trace_id
    assert [c.name for c in fake.roots[1].children] == ["handoff_confirm"]
    assert fake.roots[1].children[0].fields["metadata"]["decision"] == "handoff_sent"

    r3 = ask(bot, "Как заменить материал?")
    bot.store.log_feedback = lambda *a: None          # журнал оценок есть только у SQLite
    assert bot.feedback("s1", r3.trace_id, "down")
    assert fake.scores == [{"name": "user_feedback", "value": 0.0, "trace_id": r3.trace_id,
                            "score_id": f"{r3.trace_id}-user_feedback", "data_type": "NUMERIC",
                            "comment": None}]


def test_tracer_failure_does_not_break_turn():
    llm = ScriptedLLM(reply("answer", "Ответ.", [CHUNK.chunk_id]))
    bot, fake = traced_bot(llm, fake=FakeLangfuse(fail_on="retrieve"))
    r = ask(bot, "Как заменить материал в заказе?")
    assert r.kind is ReplyKind.ANSWER                  # ход прошёл, просто без span'а retrieve
    assert "retrieve" not in [c.name for c in fake.roots[0].children]


def test_no_keys_means_null_tracer():
    assert isinstance(build_tracer(Settings(_env_file=None).tracing), NullTracer)
    assert not build_tracer(TracingSettings(enabled=False, public_key="pk", secret_key="sk")).enabled


# ---------------------------------------------------------------- падение вне графа (ревью п. 1)
def test_crash_outside_graph_is_traced_logged_and_journaled(caplog):
    llm = ScriptedLLM(reply("answer", "Ответ.", [CHUNK.chunk_id]))
    bot, fake = traced_bot(llm)
    journal = []
    bot.store.log_turn = lambda message, resp: journal.append(resp)

    def broken_save(state):
        raise OSError("database is locked")

    bot.store.save = broken_save                       # SQLite заблокирована после графа
    with caplog.at_level("INFO"):
        r = ask(bot, "Как заменить материал в заказе?")
    assert r.kind is ReplyKind.FALLBACK and r.reason == "internal_error" and r.path == ["crash"]
    assert "OSError: database is locked" in r.steps[0].error
    root = fake.roots[0]
    assert root.fields["level"] == "ERROR" and root.fields["output"]["reason"] == "internal_error"
    assert "reason:internal_error" in fake.traces[r.trace_id]["tags"]
    assert journal == [r]                              # строка в журнале turns
    crash = next(x for x in caplog.records if getattr(x, "event", None) == "turn_crash")
    assert crash.exc_info is not None                  # стек в логе
    turn = next(x for x in caplog.records if getattr(x, "event", None) == "turn")
    assert turn.trace_id == r.trace_id and turn.reason == "internal_error"


def test_crash_in_handoff_button_is_contained():
    llm = ScriptedLLM(reply("handoff", "Это вопрос по вашей базе."))
    bot, fake = traced_bot(llm)
    r1 = ask(bot, "Как заменить материал в заказе?")

    async def boom(req):
        raise RuntimeError("неожиданная ошибка инструмента")

    bot.services.handoff.create = boom
    r2 = asyncio.run(bot.handoff_action("s1", "handoff_confirm", offer_id=r1.handoff_offer_id))
    assert r2.kind is ReplyKind.FALLBACK and r2.reason == "internal_error"
    root = fake.roots[1]
    assert root.fields["level"] == "ERROR"
    step = next(c for c in root.children if c.name == "handoff_confirm")
    assert step.fields["level"] == "ERROR"             # span действия закрыт с ошибкой, не «успешно»


def test_repeated_feedback_reuses_score_id():
    llm = ScriptedLLM(reply("answer", "Ответ.", [CHUNK.chunk_id]))
    bot, fake = traced_bot(llm)
    r = ask(bot, "Как заменить материал в заказе?")
    bot.store.log_feedback = lambda *a: None
    for rating in ("down", "down", "up"):
        bot.feedback("s1", r.trace_id, rating)
    assert {sc["score_id"] for sc in fake.scores} == {f"{r.trace_id}-user_feedback"}   # Langfuse обновит одну
    assert fake.scores[-1]["value"] == 1.0


# ---------------------------------------------------------------- версии промпта (ревью КТ3)
class FakePrompt:
    def __init__(self, name, prompt, version):
        self.name, self.prompt, self.version = name, prompt, version


class FakeLangfuseWithPrompts(FakeLangfuse):
    def __init__(self):
        super().__init__()
        self.versions: list[FakePrompt] = []

    def get_prompt(self, name, **kw):
        if not self.versions:
            raise LookupError("нет промпта")
        return self.versions[-1]

    def create_prompt(self, *, name, prompt, **kw):
        self.versions.append(FakePrompt(name, prompt, len(self.versions) + 1))
        return self.versions[-1]


def test_prompt_version_synced_once_and_linked_to_generation():
    fake = FakeLangfuseWithPrompts()
    llm = ScriptedLLM(reply("answer", "Ответ.", [CHUNK.chunk_id]), reply("answer", "Ответ.", [CHUNK.chunk_id]))
    bot, _ = traced_bot(llm, fake=fake)
    ask(bot, "Как заменить материал в заказе?")
    ask(bot, "Как заменить материал в заказе?", session="s2")
    assert len(fake.versions) == 1 and fake.versions[0].name == "generate"   # создан один раз
    gen = next(o for o in walk(fake.roots[0]) if o.name == "llm")
    assert gen.fields["prompt"] is fake.versions[0]

    tracer = bot.services.tracer
    assert tracer.prompt("generate", fake.versions[0].prompt, "generate_v0@other") is fake.versions[0]   # тот же текст
    assert tracer.prompt("generate", "новый текст", "generate_v1@abc").version == 2                 # новый — версия 2


def test_stale_problem_reset_is_a_step_in_the_trace():
    llm = ScriptedLLM(reply("answer", "Ответ.", [CHUNK.chunk_id]))
    bot, fake = traced_bot(llm)
    ask(bot, "??? не считается бумага")                       # уточнение домена
    state = bot.store.get("s1")
    for t in state.history:                                   # уточнение было 25 часов назад
        t.ts -= 25 * 3600
    ask(bot, "Как заменить материал в заказе?")
    reset = next(o for o in walk(fake.roots[1]) if o.name == "problem_reset")
    assert reset.fields["metadata"]["decision"] == "stale"
