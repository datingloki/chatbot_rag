"""Сторож (design doc 9.6, 12.2): сердцебиение, Langfuse, SLI по логу за час, повтор и
«восстановлено», без утечки токена и текстов."""
from __future__ import annotations

import json
from datetime import datetime
from types import SimpleNamespace as NS

from polybot.settings import Settings
from polybot.watchdog import check_heartbeat, check_logs, plan_messages, run, write_heartbeat

NOW = 1_796_700_000.0


def settings(**alerts) -> Settings:
    s = Settings(_env_file=None)
    s.telegram.token = s.telegram.token.__class__("123:SECRET")
    s.alerts.chat_id = alerts.pop("chat_id", "-100")
    for k, v in alerts.items():
        setattr(s.alerts, k, v)
    s.tracing.public_key = ""                       # Langfuse не настроен — не проверяем
    return s


def turn(ts: float, kind="answer", reason="grounded_answer", latency=1000.0) -> dict:
    return {"event": "turn", "turn": "turn", "ts": datetime.fromtimestamp(ts).astimezone().isoformat(),
            "trace_id": f"t{ts}", "kind": kind, "reason": reason, "latency_ms": latency}


def write_log(path, rows) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")


def test_heartbeat_missing_stale_telegram_down_and_ok(tmp_path):
    hb = tmp_path / "hb.json"
    assert check_heartbeat(hb, 180, NOW)[0].key == "heartbeat"                 # бот не запускался
    write_heartbeat(hb, True)
    data = json.loads(hb.read_text())
    assert check_heartbeat(hb, 180, data["ts"] + 10) == []
    assert "мин назад" in check_heartbeat(hb, 180, data["ts"] + 600)[0].text     # упал или завис
    write_heartbeat(hb, False, "TelegramNetworkError")
    assert "Telegram Bot API недоступен" in check_heartbeat(hb, 180, data["ts"] + 10)[0].text


def test_log_checks_thresholds():
    cfg = settings(min_turns=5, fallback_share=.2, slow_share=.1).alerts
    rows = [turn(NOW - i) for i in range(6)]
    assert check_logs(rows, cfg, 60) == []
    rows += [turn(NOW, "fallback", "retrieval_timeout"), turn(NOW, "fallback", "retrieval_timeout")]
    rows += [turn(NOW, "fallback", "internal_error"), turn(NOW, "answer", latency=20_000),
             turn(NOW, "answer", latency=16_000)]
    rows += [turn(NOW, "fallback", "llm_auth")]
    rows += [{"ts": rows[0]["ts"], "logger": "polybot.tracing", "level": "ERROR", "msg": "langfuse: …"}]
    keys = {a.key for a in check_logs(rows, cfg, 60)}
    assert keys == {"internal_error", "llm_config", "fallback", "slow", "tracing"}


def test_shares_not_judged_on_few_turns():
    cfg = settings(min_turns=5).alerts
    assert check_logs([turn(NOW, "fallback", "retrieval_timeout")], cfg, 60) == []


def test_new_repeat_and_recovered():
    a = [NS(key="heartbeat", text="Бот не отвечает")]
    msgs, st = plan_messages(a, {}, NOW, 3600)
    assert len(msgs) == 1 and msgs[0].startswith("🔴")
    msgs, st2 = plan_messages(a, st, NOW + 300, 3600)
    assert msgs == [] and st2 == st                                          # не спамим каждые 5 минут
    msgs, st3 = plan_messages(a, st2, NOW + 3600, 3600)
    assert "Всё ещё (60 мин)" in msgs[0]
    msgs, st4 = plan_messages([], st3, NOW + 3900, 3600)
    assert msgs[0].startswith("🟢 Восстановлено: heartbeat") and st4 == {}


def test_run_sends_once_keeps_state_and_hides_token(tmp_path):
    hb, state, log = tmp_path / "hb.json", tmp_path / "state.json", tmp_path / "log.jsonl"
    write_log(log, [turn(NOW - 60, "fallback", "internal_error")])
    sent = []

    def post(url, json, timeout):
        sent.append((url, json))
        return NS(status_code=200)

    code = run(settings(), NOW, heartbeat=hb, state_path=state, log=log, post=post)
    assert code == 1
    texts = [j["text"] for _, j in sent]
    assert len(texts) == 2 and all(t.startswith("[polybot dev] 🔴") for t in texts)   # бот и ошибка
    assert all(j["chat_id"] == "-100" for _, j in sent)
    assert not any("SECRET" in t for t in texts)
    sent.clear()
    assert run(settings(), NOW + 60, heartbeat=hb, state_path=state, log=log, post=post) == 1
    assert sent == []                                                        # уже отправлено


def test_failed_send_is_retried_next_run(tmp_path):
    hb, state, log = tmp_path / "hb.json", tmp_path / "state.json", tmp_path / "log.jsonl"
    code = run(settings(), NOW, heartbeat=hb, state_path=state, log=log,
               post=lambda *a, **k: NS(status_code=502))
    assert code == 2 and not state.exists()


def test_without_chat_prints(tmp_path):
    hb, state, log = tmp_path / "hb.json", tmp_path / "state.json", tmp_path / "log.jsonl"
    write_heartbeat(hb, True)
    out = []
    ts = json.loads(hb.read_text())["ts"]
    assert run(settings(chat_id=""), ts, heartbeat=hb, state_path=state, log=log, out=out.append) == 0
    assert out == []


def test_langfuse_down(tmp_path):
    s = settings()
    s.tracing.public_key = "pk"
    hb = tmp_path / "hb.json"
    write_heartbeat(hb, True)
    out = []

    def get(url, timeout):
        raise ConnectionError("refused")

    s.alerts.chat_id = ""
    code = run(s, json.loads(hb.read_text())["ts"], heartbeat=hb, state_path=tmp_path / "s.json",
               log=tmp_path / "none.jsonl", get=get, out=out.append)
    assert code == 1 and "Langfuse недоступен (ConnectionError)" in out[0]
