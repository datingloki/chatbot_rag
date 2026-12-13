"""Бюджет промпта в токенах (ревью КТ3): режутся фрагменты с конца выдачи, затем старая история;
вопрос и правила не режутся; отрезанный фрагмент нельзя процитировать."""
from __future__ import annotations

from polybot.clients.llm import ScriptedLLM
from polybot.clients.retriever import StaticRetriever
from polybot.schemas import Chunk, ReplyKind
from polybot.tokens import estimate_messages

from tests.conftest import ask, make_bot, reply


def chunks(n: int) -> list[Chunk]:
    return [Chunk(chunk_id=f"faq:a{i}#0", text="Текст фрагмента про материалы. " * 25, title=f"Статья {i}",
                  url=f"https://1cpoly.ru/q/{i}", score=0.9 - i * 0.01) for i in range(n)]


def test_default_budget_keeps_everything():
    llm = ScriptedLLM(reply("answer", "Ответ.", ["faq:a0#0"]))
    r = ask(make_bot(llm=llm, retriever=StaticRetriever(chunks(5))), "Как заменить материал в заказе?")
    gen = next(s for s in r.steps if s.node == "generate").output
    assert "dropped_fragments" not in gen and gen["prompt_tokens_est"] <= gen["prompt_budget"]
    assert all(f"[faq:a{i}#0]" in llm.calls[0][1]["content"] for i in range(5))


def test_small_budget_drops_tail_fragments_and_their_citations():
    llm = ScriptedLLM(reply("answer", "Ответ.", ["faq:a4#0"]))   # ссылка на фрагмент, который отрезан
    bot = make_bot(llm=llm, retriever=StaticRetriever(chunks(5)))
    system_and_question = 2400                                   # системный промпт ≈ 1,2 тыс. токенов
    bot.settings.limits.prompt_max_tokens = system_and_question
    r = ask(bot, "Как заменить материал в заказе?")
    gen = next(s for s in r.steps if s.node == "generate").output
    assert gen["dropped_fragments"] and "faq:a0#0" not in gen["dropped_fragments"]   # лучший остаётся
    assert "[faq:a4#0]" not in llm.calls[0][1]["content"]
    assert estimate_messages(llm.calls[0]) <= system_and_question
    assert r.kind is ReplyKind.FALLBACK and r.reason == "validation_unknown_citation"
