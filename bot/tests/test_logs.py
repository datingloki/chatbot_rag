"""Структурированные логи (design doc 9): JSON с trace_id, без текста сообщений и chat_id."""
from __future__ import annotations

import json
import logging

from polybot.clients.llm import ScriptedLLM
from polybot.logs import JsonFormatter, TraceIdFilter
from polybot.tracing import hash_id

from tests.conftest import CHUNK, ask, make_bot, reply


def capture() -> tuple[logging.Handler, list[dict]]:
    lines: list[dict] = []

    class H(logging.Handler):
        def emit(self, record):
            lines.append(json.loads(self.format(record)))

    h = H()
    h.setFormatter(JsonFormatter())
    h.addFilter(TraceIdFilter())
    return h, lines


def test_turn_event_has_trace_id_path_and_no_text():
    h, lines = capture()
    root = logging.getLogger()
    root.addHandler(h)
    old = root.level
    root.setLevel(logging.INFO)
    try:
        bot = make_bot(llm=ScriptedLLM(reply("answer", "Секретный ответ.", [CHUNK.chunk_id])))
        r = ask(bot, "Как заменить материал? телефон +7 999 123-45-67", session="tg:12345")
        logging.getLogger("polybot.retrieval").info("внутри хода")          # не из хода — без id
    finally:
        root.removeHandler(h)
        root.setLevel(old)
    turn = next(x for x in lines if x.get("event") == "turn")
    assert turn["trace_id"] == r.trace_id and turn["kind"] == "answer"
    assert turn["path"][:2] == ["input_check:ok", "domain:in"] and turn["path"][-1] == "final"
    assert turn["session"] == hash_id("tg:12345")
    raw = json.dumps(lines, ensure_ascii=False)
    assert "12345" not in raw and "Секретный" not in raw and "999" not in raw and "материал" not in raw


def test_records_inside_turn_get_trace_id():
    from polybot.logs import trace_scope

    h, lines = capture()
    log = logging.getLogger("t")
    log.addHandler(h)
    log.setLevel(logging.INFO)
    with trace_scope("abc"):
        log.warning("retrieve: timeout")
    log.warning("снаружи")
    log.removeHandler(h)
    assert [x["trace_id"] for x in lines] == ["abc", None]
