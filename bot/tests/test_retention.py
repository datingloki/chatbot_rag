"""Очистка проверяется на временной SQLite-базе."""

import json
import sqlite3
import time

from polybot.clients.handoff import SQLiteHandoff
from polybot.retention import RETENTION_SECONDS, clean_sqlite
from polybot.storage import SQLiteSessionStore


def test_retention_preview_and_apply(tmp_path):
    path = tmp_path / "pilot.sqlite3"
    now = RETENTION_SECONDS + 10_000
    cutoff = now - RETENTION_SECONDS
    SQLiteSessionStore(path).close()
    SQLiteHandoff(path).close()

    old_state = {"history": [{"ts": cutoff - 1, "text": "старая реплика"}]}
    active_state = {
        "history": old_state["history"] + [{"ts": cutoff + 1, "text": "новая реплика"}],
        "chain": ["старая реплика"],
        "handoff": {"created_at": cutoff - 1, "messages": ["старый черновик"]},
    }
    with sqlite3.connect(path) as db:
        db.executemany("INSERT INTO sessions VALUES (?, ?, ?)", [
            ("old", json.dumps(old_state), cutoff - 1),
            ("current", json.dumps(active_state), cutoff + 1),
        ])
        db.execute("INSERT INTO turns (trace_id, session_id, ts, message, kind, reply, sources, path, "
                   "latency_ms, llm_calls, cost_rub, problem_started_at) "
                   "VALUES (?, ?, ?, '', 'answer', '', '[]', '', 0, 0, 0, 0)",
                   ("old-trace", "current", cutoff))
        db.execute("INSERT INTO feedback VALUES (?, ?, ?, 'up')", ("old-trace", "current", cutoff + 1))
        db.execute("INSERT INTO solved_events VALUES (?, ?, 0, ?)", ("old-trace", "current", cutoff + 1))
        db.execute("INSERT INTO repeat_events VALUES (?, ?, 1, ?)", ("old-trace", "current", cutoff + 2))
        db.executemany("INSERT INTO handoff_requests VALUES (?, ?, ?, NULL, '[]', 'created', ?, ?)", [
            ("old-draft", "old-offer", "current", cutoff - 1, cutoff + 1),
            ("new-draft", "new-offer", "current", cutoff + 1, cutoff + 1),
        ])

    preview = clean_sqlite(path, now=now)
    assert preview == clean_sqlite(path, now=now)
    assert preview == {
        "repeat_events": 1, "solved_events": 1, "feedback": 1, "turns": 1,
        "handoff_requests": 1, "sessions": 1, "sessions_trimmed": 1,
    }
    assert clean_sqlite(path, apply=True, now=now) == preview
    assert not any(clean_sqlite(path, now=now).values())

    with sqlite3.connect(path) as db:
        current, = db.execute("SELECT state FROM sessions").fetchone()
        assert db.execute("SELECT ticket_id FROM handoff_requests").fetchall() == [("new-draft",)]
    state = json.loads(current)
    assert state["history"] == [{"ts": cutoff + 1, "text": "новая реплика"}]
    assert state["chain"] == [] and state["handoff"] is None


def _session_db(tmp_path, cutoff):
    path = tmp_path / "pilot.sqlite3"
    SQLiteSessionStore(path).close()
    old = json.dumps({"history": [{"ts": cutoff - 1, "text": "старая реплика"}]})
    mixed = json.dumps({"history": [{"ts": cutoff - 1, "text": "старая"}, {"ts": cutoff + 1, "text": "новая"}]})
    with sqlite3.connect(path) as db:
        db.executemany("INSERT INTO sessions VALUES (?, ?, ?)", [
            ("old", old, cutoff - 1), ("busy-old", old, cutoff - 1), ("busy-mixed", mixed, cutoff + 1),
        ])
    return path


def test_busy_sessions_are_left_for_the_next_run(tmp_path):
    now = RETENTION_SECONDS + 10_000
    path = _session_db(tmp_path, now - RETENTION_SECONDS)
    counts = clean_sqlite(path, apply=True, now=now, skip_sessions={"busy-old", "busy-mixed"})
    assert counts["sessions"] == 1 and counts["sessions_trimmed"] == 0
    with sqlite3.connect(path) as db:
        assert {r[0] for r in db.execute("SELECT session_id FROM sessions")} == {"busy-old", "busy-mixed"}
    counts = clean_sqlite(path, apply=True, now=now)           # ход закончился — дочищаем
    assert counts["sessions"] == 1 and counts["sessions_trimmed"] == 1


def test_retention_loop_cleans_on_start_and_survives_errors(tmp_path, monkeypatch):
    import asyncio

    import polybot.retention as retention

    path = _session_db(tmp_path, time.time() - RETENTION_SECONDS)
    calls = []
    real = retention.clean_sqlite

    def fake(p, **kw):
        calls.append(kw["skip_sessions"])
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        return real(p, **kw)

    monkeypatch.setattr(retention, "clean_sqlite", fake)
    monkeypatch.setattr(retention, "RETRY_S", 0.01)

    async def run():
        task = asyncio.create_task(retention.retention_loop(path, lambda: {"busy-mixed"}, interval_s=10))
        for _ in range(100):
            await asyncio.sleep(0.01)
            if len(calls) >= 2:
                break
        task.cancel()

    asyncio.run(run())
    assert calls[:2] == [{"busy-mixed"}, {"busy-mixed"}]       # ошибка — повтор, а не падение
    with sqlite3.connect(path) as db:
        assert {r[0] for r in db.execute("SELECT session_id FROM sessions")} == {"busy-mixed"}

