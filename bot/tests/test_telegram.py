"""Telegram-обёртка и SQLite-хранилище — без сети."""
import asyncio

from polybot.clients.llm import ScriptedLLM
from polybot.schemas import LLMUsage, PendingClarification, ReplyKind, Response, Source
from polybot.storage import SQLiteSessionStore
from polybot.telegram_bot import (OMNIDESK_SOURCE, build_dispatcher, format_reply, keyboard_rows, session_id,
                                  split_message)
from tests.conftest import ask, make_bot, reply


def _bot(tmp_path, **kw):
    bot = make_bot(**kw)
    bot.store = SQLiteSessionStore(tmp_path / "s.sqlite3")
    return bot


def test_state_survives_restart(tmp_path):
    bot = _bot(tmp_path)
    ask(bot, "??? не считается бумага")                  # уточнение домена
    bot.store.close()

    store = SQLiteSessionStore(tmp_path / "s.sqlite3")
    s = store.get("s1")
    assert s.pending is PendingClarification.DOMAIN
    assert s.clarifications == 1 and s.chain == ["??? не считается бумага"]
    assert [t.role for t in s.history] == ["user", "assistant"]
    assert s.history[1].kind is ReplyKind.CLARIFY
    assert store.get("другой").clarifications == 0


def test_history_is_trimmed(tmp_path):
    bot = _bot(tmp_path)
    bot.store.keep_history = 4
    for i in range(5):
        ask(bot, f"??? {i}")
    assert len(bot.store.get("s1").history) == 4


def test_turns_are_logged(tmp_path):
    bot = _bot(tmp_path, llm=ScriptedLLM(reply("answer", "Ответ.", ["faq:poly2-261#0"])))
    r = ask(bot, "Как учесть замену материала?")
    row = bot.store._db.execute("SELECT session_id, kind, reason, sources, path FROM turns").fetchone()
    assert row[:3] == ("s1", "answer", r.reason)
    assert "faq:poly2-261" in row[3] and row[4].startswith("input_check")


def test_solved_button_records_one_event_for_the_current_problem(tmp_path):
    bot = _bot(tmp_path, llm=ScriptedLLM(reply("answer", "Ответ.", ["faq:poly2-261#0"])))
    response = ask(bot, "Как учесть замену материала?")
    # Под ответом кнопки «Проблема решена» больше нет; старые кнопки по-прежнему работают.
    assert [label for row in keyboard_rows(response.actions, response.trace_id) for label, _ in row] \
        == ["👍 Полезно", "👎 Не помогло"]

    async def solve():
        assert not await bot.solve_problem("другой", response.trace_id)
        assert await bot.solve_problem("s1", response.trace_id)
        assert not await bot.solve_problem("s1", response.trace_id)
        assert not await bot.mark_repeated_problem("другой", response.trace_id)
        assert await bot.mark_repeated_problem("s1", response.trace_id)
        assert not await bot.mark_repeated_problem("s1", response.trace_id)

    asyncio.run(solve())
    bot.store.close()

    store = SQLiteSessionStore(tmp_path / "s.sqlite3")
    row = store._db.execute("SELECT trace_id, session_id, solved_at FROM solved_events").fetchall()
    assert len(row) == 1
    assert row[0][:2] == (response.trace_id, "s1")
    assert store.get("s1").problem_started_at == row[0][2]
    assert not store.get("s1").problem_history
    repeat = store._db.execute("SELECT trace_id, problem_started_at FROM repeat_events").fetchone()
    assert repeat == (response.trace_id, row[0][2])
    store.close()


def test_messages_of_one_chat_are_serialized():
    bot = make_bot()

    async def two():
        await asyncio.gather(bot.respond("c", "??? a"), bot.respond("c", "??? b"))

    asyncio.run(two())
    s = bot.store.get("c")
    assert s.clarifications == 2 and len(s.history) == 4    # без гонки ни один ход не потерян


def _resp(text, sources):
    return Response(trace_id="t", session_id="tg:1", kind=ReplyKind.ANSWER, text=text, sources=sources,
                    steps=[], latency_ms=1.0, llm=LLMUsage())


def test_format_reply_escapes_and_links():
    r = _resp("Поле <Сумма> & «Итог»", [
        Source(title="Замена материала", url="https://1cpoly.ru/q?a=1&id=2", doc_id="faq:poly2-261"),
        Source(title="6.2 Заказ", url="Руководство «УНФ 8. Полиграфия 2», ред. 3.0", doc_id="manual:6.2"),
        Source(title="Клиент ООО Ромашка", url="", doc_id="omnidesk:42"),
        Source(title="Другое обращение", url="", doc_id="omnidesk:43"),
    ])
    out = format_reply(r)
    assert "Поле &lt;Сумма&gt; &amp; «Итог»" in out
    assert '<a href="https://1cpoly.ru/q?a=1&amp;id=2">Замена материала</a>' in out
    assert "6.2 Заказ — Руководство" in out
    assert "Ромашка" not in out and out.count(OMNIDESK_SOURCE) == 1


def test_markdown_residue_is_cleaned():
    text = ("### Способы\n1. **В документе «Расчет заказа»:**\n   - На закладке «Материалы» выберите `Замена`.\n"
            "* Второй пункт с a*b и **незакрытым")
    out = format_reply(_resp(text, []))
    assert "*" not in out and "#" not in out and "`" not in out
    assert "<b>Способы</b>" in out and "<b>В документе «Расчет заказа»:</b>" in out
    assert "   – На закладке «Материалы» выберите Замена." in out
    assert "– Второй пункт" in out


def test_split_long_message_keeps_lines_whole():
    lines = [f"строка {i} " + "x" * 50 for i in range(200)]
    parts = split_message("\n".join(lines), limit=1000)
    assert all(len(p) <= 1000 for p in parts)
    assert "\n".join(parts).split("\n") == lines
    assert split_message("y" * 2500, limit=1000) == ["y" * 1000, "y" * 1000, "y" * 500]


def test_dispatcher_builds():
    dp = build_dispatcher(make_bot(), allowed={1})
    assert dp.sub_routers and session_id(5) == "tg:5"


def test_start_screen_says_dialogs_are_stored():
    """Прозрачность (design doc 2.3, 10.3): первый экран говорит, что диалоги сохраняются,
    сколько, зачем и что вопрос уходит провайдеру модели."""
    from polybot.telegram_bot import START

    assert "сохраняются до 90 дней" in START and "проверять и улучшать" in START
    assert "Yandex AI Studio" in START and "/new" in START


def test_id_command_shows_chat_id_for_alerts():
    """/id в группе даёт id чата для ALERTS__CHAT_ID (design doc 12.2) — без getUpdates и токена."""
    from polybot.telegram_bot import id_text

    group = id_text(42, -1001234567890, "supergroup")
    assert "Ваш id: 42" in group and "-1001234567890" in group and "ALERTS__CHAT_ID" in group
    assert "id этого чата: 42" in id_text(42, 42, "private")


def test_id_router_is_not_limited_to_private_chats():
    """/id должен отвечать в группе: основной роутер пропускает только личные чаты."""
    dp = build_dispatcher(make_bot(), allowed={1})
    service = dp.sub_routers[0]
    assert not service.message._handler.filters                     # без фильтра типа чата
    assert any("cmd_id" in h.callback.__name__ for h in service.message.handlers)


def test_clarify_offers_new_question_instead_of_solved(tmp_path):
    bot = _bot(tmp_path)
    first = ask(bot, "??? не считается бумага")                     # уточнение домена
    assert first.actions == ["new_question"]
    button = ("Новый вопрос", f"newq:{first.trace_id}")
    assert keyboard_rows(first.actions, first.trace_id) == [[button]]
    assert len(button[1].encode()) <= 64

    async def press():
        assert not await bot.new_question("другой", first.trace_id)
        assert await bot.new_question("s1", first.trace_id)
        assert not await bot.new_question("s1", first.trace_id)     # старая кнопка: проблема уже новая

    asyncio.run(press())
    state = bot.store.get("s1")
    assert state.chain == [] and state.clarifications == 0 and state.pending is None
    assert bot.store._db.execute("SELECT count(*) FROM solved_events").fetchone()[0] == 0


def test_stale_clarification_chain_is_reset_after_a_day(tmp_path):
    bot = _bot(tmp_path, llm=ScriptedLLM(reply("answer", "Ответ.", ["faq:poly2-261#0"])))
    ask(bot, "??? не считается бумага")                              # уточнение домена
    state = bot.store.get("s1")
    for t in state.history:                                          # уточнение было 25 часов назад
        t.ts -= 25 * 3600
    state.problem_started_at -= 25 * 3600
    bot.store.save(state)

    r = ask(bot, "Как учесть замену материала?")
    assert r.steps[0].node == "problem_reset" and r.steps[0].decision == "stale"
    assert r.kind is ReplyKind.ANSWER
    state = bot.store.get("s1")
    assert state.chain == [] and state.clarifications == 0
    assert [t.text for t in state.problem_history][0] == "Как учесть замену материала?"


def test_fresh_clarification_chain_is_kept(tmp_path):
    bot = _bot(tmp_path)
    ask(bot, "??? не считается бумага")
    r = ask(bot, "??? и краска")
    assert all(s.node != "problem_reset" for s in r.steps)
    assert bot.store.get("s1").chain == ["??? не считается бумага", "??? и краска"]


def test_thumbs_up_closes_the_problem_thumbs_down_does_not(tmp_path):
    bot = _bot(tmp_path, llm=ScriptedLLM(reply("answer", "Ответ.", ["faq:poly2-261#0"]),
                                         reply("answer", "Ответ.", ["faq:poly2-261#0"])))
    down = ask(bot, "Как учесть замену материала?", session="d")
    up = ask(bot, "Как учесть замену материала?", session="u")
    started = bot.store.get("u").problem_started_at

    async def rate():
        assert not await bot.rate_answer("d", down.trace_id, "down")
        assert await bot.rate_answer("u", up.trace_id, "up")
        assert not await bot.rate_answer("u", up.trace_id, "up")      # повтор: проблема уже закрыта

    asyncio.run(rate())
    assert bot.store.get("u").problem_started_at > started
    rows = bot.store._db.execute("SELECT trace_id, session_id FROM solved_events").fetchall()
    assert rows == [(up.trace_id, "u")]
    assert bot.store.feedback_summary()["up"] == 1 and bot.store.feedback_summary()["down"] == 1


def test_bot_reports_busy_sessions():
    import asyncio

    from polybot.bot import Bot

    bot = Bot.__new__(Bot)
    from collections import defaultdict
    bot._locks = defaultdict(asyncio.Lock)

    async def run():
        await bot._locks["tg:1"].acquire()
        bot._locks["tg:2"]
        return bot.busy_sessions()

    assert asyncio.run(run()) == {"tg:1"}


def test_retention_task_is_off_for_memory_store_or_zero_interval(monkeypatch):
    from polybot.settings import Settings
    from polybot.telegram_bot import start_retention

    s = Settings(_env_file=None)
    s.storage.backend = "memory"
    assert start_retention(s, object()) is None
    s.storage.backend = "sqlite"
    s.storage.retention_interval_s = 0
    assert start_retention(s, object()) is None


def test_delivery_timings_user_ttft_is_first_sent_part():
    from polybot.telegram_bot import delivery_timings

    # Telegram получил в 100.0, шлюз — в 100.4, ответ готов в 102.4, две части сообщения
    t = delivery_timings(100.0, 100.4, 102.4, [(102.4, 102.6), (102.6, 102.9)])
    assert t["in_lag_ms"] == 400.0 and t["respond_ms"] == 2000.0
    assert t["gw_ttft_ms"] == 2200.0 and t["gw_e2e_ms"] == 2500.0
    assert t["tg_ttft_ms"] == 2600.0 and t["tg_e2e_ms"] == 2900.0
    assert t["send_ms"] == 500.0 and t["parts"] == 2.0
    # message.date округлён вниз до секунды: отрицательной задержки не бывает
    assert delivery_timings(101.0, 100.9, 101.0, [(101.0, 101.1)])["in_lag_ms"] == 0.0


def test_record_delivery_logs_and_scores_the_turn(caplog):
    import logging

    from polybot.bot import Bot

    scores = []
    bot = Bot.__new__(Bot)
    bot.services = type("S", (), {"tracer": type("T", (), {
        "score": lambda self, tid, name, v: scores.append((tid, name, v))})()})()
    with caplog.at_level(logging.INFO):
        bot.record_delivery("abc", {"tg_ttft_ms": 2600.0, "tg_e2e_ms": 2900.0, "in_lag_ms": 400.0,
                                    "send_ms": 500.0, "parts": 2.0})
    assert ("abc", "delivery_tg_e2e_ms", 2900.0) in scores and len(scores) == 4
    assert any(getattr(r, "event", None) == "delivery" for r in caplog.records)


def test_help_and_description_fit_telegram_limits():
    """/help и профиль бота (design doc 4.5): лимиты Telegram — 512 и 120 символов."""
    from polybot import texts
    from polybot.telegram_bot import START

    assert "/help" in START and "/new" in texts.HELP
    assert len(texts.DESCRIPTION) <= 512 and len(texts.SHORT_DESCRIPTION) <= 120
    assert "опишите его" in texts.REFUSE                   # отказ со следующим шагом (M07)
