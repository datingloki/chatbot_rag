"""Попытки инструментов видны (ревью п. 2): упавшая первая попытка LLM не теряется, её время и
токены — в расходе хода, число повторов — в итоге хода для дашборда."""
from __future__ import annotations

import asyncio

from polybot.clients.llm import LLMResult, OpenAICompatibleLLM
from polybot.errors import ToolError, ToolErrorKind
from polybot.logs import turn_summary
from polybot.schemas import ReplyKind
from polybot.settings import LLMSettings

from tests.conftest import CHUNK, ask, make_bot, reply


def llm_with(*outcomes):
    llm = OpenAICompatibleLLM(LLMSettings(api_key="k"))
    queue = list(outcomes)

    async def fake_attempt(params, timeout):
        await asyncio.sleep(0.01)
        item = queue.pop(0)
        if isinstance(item, ToolError):
            raise item
        return item
    llm._attempt = fake_attempt
    return llm


def ok(text: str) -> LLMResult:
    return LLMResult(text=text, model="m", prompt_tokens=1000, completion_tokens=100, latency_ms=10.0)


def test_retry_is_visible_in_step_and_summary():
    llm = llm_with(ToolError("llm", ToolErrorKind.UNAVAILABLE, "503"),
                   ok(reply("answer", "Ответ.", [CHUNK.chunk_id])))
    r = ask(make_bot(llm=llm), "Как заменить материал в заказе?")
    assert r.kind is ReplyKind.ANSWER
    gen = next(s for s in r.steps if s.node == "generate")
    tries = gen.output["attempts"]
    assert [(a["attempt"], a["ok"], a["kind"]) for a in tries] == [(1, False, "unavailable"), (2, True, None)]
    assert r.llm.latency_ms >= 10.0 + tries[0]["latency_ms"]          # время упавшей попытки учтено
    assert turn_summary(r)["tool_attempts"]["llm"] == {"attempts": 2, "failed": 1}


def test_empty_answer_tokens_are_charged():
    err = ToolError("llm", ToolErrorKind.BAD_RESPONSE, "пустой ответ")
    err.prompt_tokens, err.completion_tokens = 2000, 700                # ответ обрезан, но оплачен
    r = ask(make_bot(llm=llm_with(err)), "Как заменить материал в заказе?")
    assert r.kind is ReplyKind.FALLBACK and r.reason == "llm_bad_response"
    assert r.llm.prompt_tokens == 2000 and r.llm.cost_rub == round((2000 * 0.2 + 700 * 0.3) / 1000, 6)


def test_timeout_cost_is_unknown_not_zero():
    t = ToolError("llm", ToolErrorKind.TIMEOUT, "12 с")
    r = ask(make_bot(llm=llm_with(t, t)), "Как заменить материал в заказе?")
    assert r.reason == "llm_timeout"
    assert r.llm.cost_rub == 0 and r.llm.cost_unknown_calls == 2       # известная часть 0, но не «бесплатно»
    assert r.llm.cost_rub_max > 2 * 700 * 0.3 / 1000                    # оценка сверху: промпт + max_tokens
    assert turn_summary(r)["cost_unknown_calls"] == 2


def test_rejected_request_cost_is_known_zero():
    r = ask(make_bot(llm=llm_with(ToolError("llm", ToolErrorKind.AUTH, "401"))), "Как заменить материал?")
    assert r.llm.cost_unknown_calls == 0 and r.llm.cost_rub_max == 0  # 401: провайдер не обрабатывал
