"""Реплей (design doc 9): ход, записанный в трейсе, переигрывается без инструментов и даёт тот же итог."""
from __future__ import annotations

import asyncio

from harness.replay import Recorded, replay_one
from polybot.clients.llm import ScriptedLLM
from polybot.errors import ToolError, ToolErrorKind
from polybot.schemas import SessionState
from polybot.settings import Settings

from tests.conftest import CHUNK, ask, make_bot, reply


def record(bot_resp, message: str) -> Recorded:
    steps = [{"node": s.node, "decision": s.decision, "output": s.output} for s in bot_resp.steps]
    path = [f"{s['node']}:{s['decision']}" if s["decision"] else s["node"] for s in steps]
    return Recorded(trace_id=bot_resp.trace_id, message=message, steps=steps,
                    session=SessionState(session_id="r1"),
                    recorded={"kind": str(bot_resp.kind), "reason": bot_resp.reason,
                              "text": bot_resp.text, "path": path})


def settings() -> Settings:
    return Settings(_env_file=None)


def test_replay_reproduces_answer_without_tools():
    msg = "Как заменить материал в заказе?"
    r = ask(make_bot(llm=ScriptedLLM(reply("answer", "Замените на закладке.", [CHUNK.chunk_id]))), msg)
    res = asyncio.run(replay_one(record(r, msg), settings()))
    assert res["status"] == "same", res


def test_replay_reproduces_llm_error():
    msg = "Как заменить материал в заказе?"
    err = ToolError("llm", ToolErrorKind.TIMEOUT, "x")
    r = ask(make_bot(llm=ScriptedLLM(err, err)), msg)
    res = asyncio.run(replay_one(record(r, msg), settings()))
    assert res["status"] == "same" and res["replayed"]["reason"] == "llm_timeout"


def test_what_if_needs_live_call_when_generation_was_not_recorded():
    msg = "Как заменить материал в заказе?"
    bot = make_bot()
    bot.settings.retrieval.min_score = 0.99          # записали ход без опоры → без генерации
    r = ask(bot, msg)
    assert r.reason == "no_evidence"
    s = settings()
    s.retrieval.min_score = 0.5                        # теперь опора есть, а ответа LLM в записи нет
    res = asyncio.run(replay_one(record(r, msg), s))
    assert res["status"] == "needs_live_call" and res["missing"] == ["generate"]


def test_langfuse_steps_follow_trace_path_not_start_time():
    from harness.replay import order_by_path

    # startTime совпал до миллисекунды: Langfuse отдал узлы не по порядку и со служебным queue
    children = [{"name": n} for n in ("domain", "input_check", "queue", "retrieve", "generate",
                                      "evidence_gate", "final", "validate")]
    path = ["input_check:ok", "domain:in", "retrieve:ok", "evidence_gate:found", "generate:ok",
            "validate:ok", "final"]
    assert [o["name"] for o in order_by_path(children, path)] == [p.split(":")[0] for p in path]
    assert order_by_path(children, None) == children
