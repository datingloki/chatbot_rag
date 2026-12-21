"""Полные диалоги: поле dialog и прогон с симулятором пользователя — без сети и индекса."""
import asyncio
import json

from harness.dialogs import (DONT_KNOW, NO_MORE, Judge, LLMUser, Relevance, Requested, ScriptedUser, build,
                             derive_dialog, run_dialog, summarize)
from harness.run import SourceChecker
from polybot.clients.llm import ScriptedLLM
from polybot.clients.retriever import StaticRetriever
from tests.conftest import CHUNK, make_bot, reply

K5 = {"case_id": "D1", "primary_class": "K5", "expected_action": "answer", "clarification_limit": 5,
      "origin": "synthetic_from_manual", "origin_type": "synthetic_from_manual",
      "input": {"history": [{"role": "user", "text": "Подскажите по теме материалов."},
                            {"role": "assistant", "text": "Что именно нужно?"}],
                "user_message": "Как учесть замену материала после расчета заказа?"},
      "evidence": [{"faq_id": "poly2-261"}]}
K6_CHAIN = {**K5, "case_id": "D2", "primary_class": "K6", "expected_action": "offer_handoff",
            "input": {"history": [{"role": "user", "text": "Не работает обновление."},
                                  *[t for i in range(4) for t in ({"role": "assistant", "text": f"Вопрос {i}?"},
                                                                  {"role": "user", "text": f"Ответ {i}."})],
                                  {"role": "assistant", "text": "Вопрос 4?"}],
                      "user_message": "Текста ошибки нет."}}


def test_dialog_derived_from_case_fields():
    d = derive_dialog(K5)
    assert d["first_message"] == "Подскажите по теме материалов."
    assert d["user_replies"] == ["Как учесть замену материала после расчета заказа?"]
    assert d["reference_questions"] == ["Что именно нужно?"]
    assert d["expected_outcome"] == "answer" and d["max_clarifications"] == 5
    assert len(derive_dialog(K6_CHAIN)["user_replies"]) == 5
    assert derive_dialog({**K5, "primary_class": "K3"}) is None      # у K3 нет ответа пользователя и итога


def test_scripted_user_runs_out_of_replies():
    d = derive_dialog(K5)
    assert asyncio.run(ScriptedUser().reply(d, "?", 0, set()))["text"] == d["user_replies"][0]
    assert asyncio.run(ScriptedUser().reply(d, "?", 1, {0}))["text"] == NO_MORE


def test_bot_asks_then_answers():
    llm = ScriptedLLM(reply("clarify", "Что именно нужно?"),
                      reply("answer", "Замените материал на закладке «Материалы».", [CHUNK.chunk_id]))
    bot = make_bot(llm=llm, retriever=StaticRetriever([CHUNK]))
    case = {**K5, "dialog": derive_dialog(K5)}
    row = asyncio.run(run_dialog(bot, case, ScriptedUser(), 0, SourceChecker()))
    assert row["outcome_ok"] and row["final_action"] == "answer"
    assert row["clarifications"] == 1 and not row["over_limit"] and row["after_replies_exhausted"] == 0
    assert row["source_verdict"] == "source_ok"
    assert row["bot_questions"] == ["Что именно нужно?"]
    # второй ход бот получил ответ пользователя, а не готовую историю
    assert row["turns"][1]["user"] == K5["input"]["user_message"]


def test_bot_that_keeps_asking_stops_at_limit():
    bot = make_bot(llm=ScriptedLLM(*[reply("clarify", f"Ещё вопрос {i}?") for i in range(8)]),
                   retriever=StaticRetriever([CHUNK]))
    case = {**K6_CHAIN, "dialog": derive_dialog(K6_CHAIN)}
    row = asyncio.run(run_dialog(bot, case, ScriptedUser(), 0, SourceChecker()))
    assert row["final_action"] == "offer_handoff" and row["final_reason"] == "clarify_limit"
    assert row["clarifications"] == 5 and not row["over_limit"] and row["outcome_ok"]


def test_answer_without_asking_is_counted():
    bot = make_bot(llm=ScriptedLLM(reply("answer", "Ответ.", [CHUNK.chunk_id])), retriever=StaticRetriever([CHUNK]))
    row = asyncio.run(run_dialog(bot, {**K5, "dialog": derive_dialog(K5)}, ScriptedUser(), 0, SourceChecker()))
    s = summarize([row])
    assert s["D1_outcome_ok"]["n"] == 1 and s["asked_on_first_turn"]["n"] == 0
    assert s["D3_clarifications"]["distribution"] == {0: 1}


def test_build_keeps_file_format(tmp_path):
    p = tmp_path / "cases.jsonl"
    rows = [K5, {**K5, "case_id": "D3", "primary_class": "K2"}]
    p.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows),
                 encoding="utf-8")
    rep = build(p, write=True)
    assert rep["dialogs"] == {"K5": 1}
    lines = p.read_text(encoding="utf-8").splitlines()
    assert '"dialog":{' in lines[0] and "dialog" not in lines[1] and ", " not in lines[1]
    assert build(p, write=True)["dialogs"] == {"K5": 1}                # повторный запуск ничего не ломает



# ---------------------------------------------------------------- пользователь сообщает только запрошенное (ревью КТ3)
class FakeJson:
    """Подмена модели симулятора/судьи: отдаёт заданные ответы и запоминает промпты."""

    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    async def ask(self, prompt):
        self.prompts.append(prompt)
        return self.answers.pop(0), 0.01


def llm_user(*answers) -> LLMUser:
    u = LLMUser.__new__(LLMUser)
    u.model = FakeJson(*answers)
    return u


def test_llm_user_reveals_only_requested_facts_verbatim():
    d = derive_dialog(K6_CHAIN)                           # 5 реплик: «Ответ 0.» … «Текста ошибки нет.»
    u = llm_user(Requested(facts=[2]), Requested(facts=[]), Requested(facts=[2, 99]))
    a = asyncio.run(u.reply(d, "Что происходит при запуске?", 0, set()))
    assert a["text"] == d["user_replies"][1] and a["revealed"] == [1]      # только запрошенная, дословно
    assert asyncio.run(u.reply(d, "Какой у вас релиз?", 1, {1}))["text"] == DONT_KNOW
    again = asyncio.run(u.reply(d, "Что происходит?", 2, {1}))
    assert again["text"] == DONT_KNOW and again["revealed"] == []          # уже сказанное и чужие номера — нет
    assert asyncio.run(u.reply(derive_dialog(K5), "?", 1, {0}))["text"] == NO_MORE   # всё сказано — без модели


def test_wrong_question_no_longer_gets_the_answer():
    """Тот же бот, что спросил не о том: scripted всё равно выдаёт нужный факт, llm — «не знаю»."""
    def bot():
        return make_bot(llm=ScriptedLLM(reply("clarify", "Какой у вас релиз?"),
                                        reply("answer", "Ответ.", [CHUNK.chunk_id]),
                                        reply("handoff", "Без сведений не помочь.")),
                        retriever=StaticRetriever([CHUNK]))
    case = {**K5, "dialog": derive_dialog(K5)}
    scripted = asyncio.run(run_dialog(bot(), case, ScriptedUser(), 0, SourceChecker()))
    strict = asyncio.run(run_dialog(bot(), case, llm_user(Requested(facts=[])), 0, SourceChecker()))
    assert scripted["turns"][1]["user"] == K5["input"]["user_message"] and scripted["questions_with_new_info"] == 1
    assert strict["turns"][1]["user"] == DONT_KNOW and strict["questions_with_new_info"] == 0
    assert strict["user_dont_know"] == 1


def test_judge_rates_each_clarification():
    bot = make_bot(llm=ScriptedLLM(reply("clarify", "Что именно нужно?"),
                                   reply("answer", "Ответ.", [CHUNK.chunk_id])), retriever=StaticRetriever([CHUNK]))
    judge = Judge.__new__(Judge)
    judge.model = FakeJson(Relevance(verdict="relevant", reason="спрашивает о сути вопроса"))
    row = asyncio.run(run_dialog(bot, {**K5, "dialog": derive_dialog(K5)}, ScriptedUser(), 0, SourceChecker(), judge))
    assert row["relevance"] == ["relevant"] and row["turns"][0]["relevance"]["reason"]
    assert "Что именно нужно?" in judge.model.prompts[0] and K5["input"]["user_message"] in judge.model.prompts[0]
    s = summarize([row])
    assert s["D6_relevance"]["relevant"]["n"] == 1 and s["cost_rub"]["judge"] == 0.01


def test_repeating_bot_stops_and_d7_still_counts_repeats():
    bot = make_bot(llm=ScriptedLLM(*[reply("clarify", "Какой у вас релиз?") for _ in range(8)]),
                   retriever=StaticRetriever([CHUNK]))
    row = asyncio.run(run_dialog(bot, {**K6_CHAIN, "dialog": derive_dialog(K6_CHAIN)},
                                 llm_user(*[Requested(facts=[])] * 5), 0, SourceChecker()))
    # бот больше не может повторить вопрос дословно: после «не знаю» — консультант
    assert row["final_reason"] == "clarify_repeated" and row["clarifications"] == 1 and row["repeated_question"] == 0
    # метрика D7 остаётся детектором регрессии: строка с повторами считается
    assert summarize([{**row, "repeated_question": 3}])["D7_dialogs_with_repeated_question"]["n"] == 1
