"""Схема ответа модели из Pydantic (ревью КТ3): в запросе к провайдеру — ровно та же JSON Schema,
что была написана вручную; разбор и коды ошибок validate — прежние."""
from __future__ import annotations

from polybot.clients.llm import ScriptedLLM
from polybot.nodes.rag import REPLY_SCHEMA

from tests.conftest import CHUNK, ask, make_bot, reply

HANDWRITTEN = {
    "type": "object",
    "properties": {
        "type": {"type": "string", "enum": ["answer", "clarify", "handoff", "out_of_domain", "professional_advice"]},
        "text": {"type": "string"},
        "cited_chunk_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["type", "text", "cited_chunk_ids"],
    "additionalProperties": False,
}


def test_schema_sent_to_provider_unchanged():
    assert REPLY_SCHEMA == HANDWRITTEN


def reason(raw: str) -> str:
    return ask(make_bot(llm=ScriptedLLM(raw)), "Как заменить материал в заказе?").reason


def test_parse_errors_keep_their_codes():
    assert reason("не json") == "validation_bad_json"
    assert reason('{"type": "answer"}') == "validation_bad_schema"                       # нет полей
    assert reason('{"type": "poem", "text": "x", "cited_chunk_ids": []}') == "validation_bad_schema"
    assert reason('{"type": "answer", "text": "x", "cited_chunk_ids": [1]}') == "validation_bad_schema"
    assert reason('{"type": "answer", "text": "  ", "cited_chunk_ids": []}') == "validation_bad_schema"
    assert reason(reply("answer", "Ответ.", [])) == "validation_uncited_answer"            # бизнес-проверка
    assert reason('```json\n' + reply("answer", "Ответ.", [CHUNK.chunk_id]) + '\n```') == "grounded_answer"
