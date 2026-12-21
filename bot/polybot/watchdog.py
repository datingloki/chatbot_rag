"""Сторож: алерты в служебный чат Telegram (design doc 9.6, 10.4, 12.2).

Запускается по cron раз в 5 минут отдельным процессом — поэтому замечает и упавший бот:

    */5 * * * * cd /opt/chatbot_rag/bot && .venv/bin/python -m polybot.watchdog

Проверки (пороги — `ALERTS__*` в bot/.env, `AlertSettings`):

- `heartbeat` — бот жив и видит Telegram: процесс бота раз в `heartbeat_interval_s` вызывает
  `getMe` и пишет `data/heartbeat.json`; файл старше `heartbeat_stale_s` или `telegram_ok: false`
  → алерт (F17, F18 в 10.4);
- `langfuse` — `GET /api/public/health` Langfuse не отвечает (F16), если трейсинг настроен;
- по JSON-логу бота за последние `window_min` минут (`data/polybot.log.jsonl` и вчерашний файл):
  - `internal_error` — хотя бы один ход с внутренней ошибкой (F8, F9);
  - `llm_config` — ключ, квота или модель: `llm_auth` / `llm_bad_request` (F3) — сами не пройдут;
  - `fallback` — доля fallback не меньше `fallback_share` при числе ходов от `min_turns` (F1, F2, F4);
  - `slow` — доля ходов дольше 15 с не меньше `slow_share` при числе ходов от `min_turns` (M13);
  - `tracing` — ошибки SDK Langfuse в логе (их глушит `tracing._observe`, F16).

Алерт уходит при появлении, повторяется раз в `repeat_min`, пока не пройдёт, и при восстановлении
приходит «восстановлено». Что уже отправлено — `data/watchdog_state.json`. Без `ALERTS__CHAT_ID`
сообщения печатаются в stdout (cron пришлёт их почтой). Код выхода: 0 — всё в порядке,
1 — есть активные алерты, 2 — не удалось отправить в Telegram.

Тексты сообщений пользователей сторож не читает и не пересылает: событие `turn` в логе их
не содержит (9.2).
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from polybot.settings import BOT_DIR, Settings

logger = logging.getLogger(__name__)

DATA = BOT_DIR / "data"
HEARTBEAT = DATA / "heartbeat.json"
STATE = DATA / "watchdog_state.json"
LOG = DATA / "polybot.log.jsonl"
SLOW_MS = 15_000


@dataclass
class Alert:
    key: str
    text: str


# ---------------------------------------------------------------- сердцебиение (процесс бота)
def write_heartbeat(path: Path, telegram_ok: bool, error: str | None = None) -> None:
    """Атомарно: сторож не прочитает полузаписанный файл."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"ts": time.time(), "telegram_ok": telegram_ok, "error": error}),
                   encoding="utf-8")
    tmp.replace(path)


async def heartbeat_loop(tg: Any, path: Path = HEARTBEAT, interval_s: float = 60) -> None:
    """Задача в процессе бота: `getMe` подтверждает, что Bot API доступен с этим токеном."""
    import asyncio

    while True:
        try:
            await tg.get_me()
            write_heartbeat(path, True)
        except asyncio.CancelledError:
            raise
        except Exception as exc:                     # noqa: BLE001 — сбой Telegram не роняет бот
            write_heartbeat(path, False, type(exc).__name__)
        await asyncio.sleep(interval_s)


# ---------------------------------------------------------------- проверки
def check_heartbeat(path: Path, stale_s: float, now: float) -> list[Alert]:
    if not path.exists():
        return [Alert("heartbeat", "Бот не запущен: нет файла сердцебиения data/heartbeat.json.")]
    try:
        hb = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return [Alert("heartbeat", "Файл сердцебиения бота повреждён.")]
    age = now - float(hb.get("ts") or 0)
    if age > stale_s:
        return [Alert("heartbeat", f"Бот не отвечает: последнее сердцебиение {age / 60:.0f} мин назад "
                                   "(процесс упал или завис).")]
    if not hb.get("telegram_ok"):
        return [Alert("heartbeat", f"Бот работает, но Telegram Bot API недоступен ({hb.get('error')}): "
                                   "сообщения пользователям не доходят.")]
    return []


def check_langfuse(host: str, timeout_s: float, get: Callable[..., Any] | None = None) -> list[Alert]:
    if get is None:
        import httpx

        get = httpx.get
    try:
        r = get(f"{host}/api/public/health", timeout=timeout_s)
        if r.status_code == 200:
            return []
        detail = f"HTTP {r.status_code}"
    except Exception as exc:                         # noqa: BLE001
        detail = type(exc).__name__
    return [Alert("langfuse", f"Langfuse недоступен ({detail}): трейсы не сохраняются, "
                              "SLI считайте по логам (`harness.dashboard --logs`).")]


def log_files(log: Path) -> list[Path]:
    """Текущий лог и последний ротированный: окно в час может захватить полночь."""
    rotated = sorted(log.parent.glob(log.name + ".*"))
    return [*rotated[-1:], log] if log.exists() else rotated[-1:]


def read_records(files: Iterable[Path], since: float) -> list[dict[str, Any]]:
    out = []
    for f in files:
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                    if datetime.fromisoformat(r["ts"]).timestamp() >= since:
                        out.append(r)
                except (json.JSONDecodeError, KeyError, ValueError):
                    continue
    return out


def check_logs(records: list[dict[str, Any]], cfg: Any, window_min: int) -> list[Alert]:
    turns = [r for r in records if r.get("event") == "turn" and r.get("turn", "turn") == "turn"]
    n, alerts = len(turns), []
    where = f"за {window_min} мин"

    def ids(rows: list[dict[str, Any]]) -> str:
        return ", ".join(str(r.get("trace_id")) for r in rows[-3:])

    internal = [r for r in turns if r.get("reason") == "internal_error"]
    if internal:
        alerts.append(Alert("internal_error", f"Внутренние ошибки {where}: {len(internal)} из {n} ходов. "
                                              f"trace_id: {ids(internal)}"))
    cfg_err = [r for r in turns if r.get("reason") in ("llm_auth", "llm_bad_request")]
    if cfg_err:
        reasons = ", ".join(sorted({r["reason"] for r in cfg_err}))
        alerts.append(Alert("llm_config", f"LLM отклоняет запросы ({reasons}) {where}: {len(cfg_err)} ходов. "
                                          "Проверьте ключ, грант и URI модели — само не пройдёт. "
                                          f"trace_id: {ids(cfg_err)}"))
    if n >= cfg.min_turns:
        fb = [r for r in turns if r.get("kind") == "fallback"]
        if len(fb) / n >= cfg.fallback_share:
            top = {}
            for r in fb:
                top[r.get("reason")] = top.get(r.get("reason"), 0) + 1
            reasons = ", ".join(f"{k} {v}" for k, v in sorted(top.items(), key=lambda kv: -kv[1]))
            alerts.append(Alert("fallback", f"Fallback {where}: {len(fb)} из {n} ходов ({100 * len(fb) / n:.0f}%; "
                                            f"порог {100 * cfg.fallback_share:.0f}%). Причины: {reasons}"))
        slow = [r for r in turns if float(r.get("latency_ms") or 0) > SLOW_MS]
        if len(slow) / n >= cfg.slow_share:
            alerts.append(Alert("slow", f"Медленные ответы {where}: {len(slow)} из {n} ходов дольше 15 с "
                                        f"(порог {100 * cfg.slow_share:.0f}%). trace_id: {ids(slow)}"))
    tracing = [r for r in records if r.get("logger") == "polybot.tracing" and r.get("level") == "ERROR"]
    if tracing:
        alerts.append(Alert("tracing", f"Ошибки отправки трейсов в Langfuse {where}: {len(tracing)}. "
                                       "Часть трейсов потеряна."))
    return alerts


# ---------------------------------------------------------------- состояние и отправка
def plan_messages(alerts: list[Alert], state: dict[str, Any], now: float,
                  repeat_s: float) -> tuple[list[str], dict[str, Any]]:
    """Что отправить сейчас: новые алерты, повтор давно активных, «восстановлено» для прошедших."""
    msgs, new_state = [], {}
    for a in alerts:
        old = state.get(a.key)
        if old is None:
            msgs.append(f"🔴 {a.text}")
            new_state[a.key] = {"since": now, "last_sent": now}
        elif now - old["last_sent"] >= repeat_s:
            mins = (now - old["since"]) / 60
            msgs.append(f"🔴 Всё ещё ({mins:.0f} мин): {a.text}")
            new_state[a.key] = {**old, "last_sent": now}
        else:
            new_state[a.key] = old
    for key, old in state.items():
        if key not in new_state:
            msgs.append(f"🟢 Восстановлено: {key} (длилось {(now - old['since']) / 60:.0f} мин).")
    return msgs, new_state


def send_telegram(token: str, chat_id: str, text: str, post: Callable[..., Any] | None = None) -> bool:
    """Ошибку не печатаем целиком: в URL запроса — токен бота."""
    if post is None:
        import httpx

        post = httpx.post
    try:
        r = post(f"https://api.telegram.org/bot{token}/sendMessage",
                 json={"chat_id": chat_id, "text": text, "disable_web_page_preview": True}, timeout=10)
        return r.status_code == 200
    except Exception as exc:                         # noqa: BLE001
        logger.warning("watchdog: не удалось отправить алерт", extra={"error": type(exc).__name__})
        return False


def run(settings: Settings, now: float | None = None, *, heartbeat: Path = HEARTBEAT, state_path: Path = STATE,
        log: Path = LOG, get: Callable[..., Any] | None = None, post: Callable[..., Any] | None = None,
        out: Callable[[str], None] = print) -> int:
    cfg = settings.alerts
    now = time.time() if now is None else now
    alerts = check_heartbeat(heartbeat, cfg.heartbeat_stale_s, now)
    if settings.tracing.enabled and settings.tracing.public_key:
        alerts += check_langfuse(settings.tracing.host, settings.tracing.timeout_s, get)
    since = (datetime.fromtimestamp(now) - timedelta(minutes=cfg.window_min)).timestamp()
    alerts += check_logs(read_records(log_files(log), since), cfg, cfg.window_min)

    try:
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    except (OSError, json.JSONDecodeError):
        state = {}
    msgs, new_state = plan_messages(alerts, state, now, cfg.repeat_min * 60)

    ok = True
    token, chat = settings.telegram.token.get_secret_value(), cfg.chat_id
    prefix = f"[polybot {settings.tracing.environment}] "
    for m in msgs:
        if token and chat:
            ok = send_telegram(token, chat, prefix + m, post) and ok
        else:
            out(prefix + m)
    if ok:                                           # не отправилось — повторим в следующий запуск
        state_path.write_text(json.dumps(new_state, ensure_ascii=False), encoding="utf-8")
    return 2 if not ok else (1 if alerts else 0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Алерты по сердцебиению бота, Langfuse и логу за последний час")
    ap.add_argument("--test", action="store_true", help="отправить пробное сообщение в служебный чат")
    args = ap.parse_args()
    settings = Settings()
    if args.test:
        token, chat = settings.telegram.token.get_secret_value(), settings.alerts.chat_id
        if not (token and chat):
            raise SystemExit("нужны TELEGRAM__TOKEN и ALERTS__CHAT_ID в bot/.env")
        ok = send_telegram(token, chat, f"[polybot {settings.tracing.environment}] Проверка алертов: связь есть.")
        print(f"отправлено в чат {chat}" if ok else
              f"не удалось отправить в чат {chat}: проверьте ALERTS__CHAT_ID (у группы — с минусом) "
              "и что бот — участник чата")
        raise SystemExit(0 if ok else 2)
    raise SystemExit(run(settings))


if __name__ == "__main__":
    main()
