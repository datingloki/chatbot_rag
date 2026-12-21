"""Очистка Langfuse старше 90 дней (C08): ищет по toTimestamp, удаляет пачками только с --apply."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import httpx

from polybot.langfuse_retention import clean_langfuse

NOW = datetime(2026, 12, 7, tzinfo=timezone.utc)


def fake(n_old: int):
    calls: list[tuple[str, dict]] = []
    old = [f"{i:032x}" for i in range(n_old)]

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            q = dict(req.url.params)
            calls.append(("GET", q))
            assert q["toTimestamp"].startswith("2026-09-08")          # 7.12 − 90 дней
            page, limit = int(q["page"]), int(q["limit"])
            data = [{"id": t} for t in old[(page - 1) * limit: page * limit]]
            return httpx.Response(200, json={"data": data, "meta": {"totalPages": max(1, -(-n_old // limit))}})
        body = json.loads(req.content)
        calls.append(("DELETE", body))
        return httpx.Response(200, json={"message": "ok"})

    return httpx.Client(transport=httpx.MockTransport(handler)), calls


def test_preview_deletes_nothing():
    http, calls = fake(150)
    r = clean_langfuse(http, "http://lf/api/public", now=NOW)
    assert r["expired_traces"] == 150 and r["deleted"] == 0
    assert all(c[0] == "GET" for c in calls)


def test_apply_deletes_in_batches_after_listing():
    http, calls = fake(150)
    r = clean_langfuse(http, "http://lf/api/public", now=NOW, apply=True)
    assert r["deleted"] == 150
    deletes = [c[1]["traceIds"] for c in calls if c[0] == "DELETE"]
    assert [len(d) for d in deletes] == [100, 50]
    first_delete = next(i for i, c in enumerate(calls) if c[0] == "DELETE")
    assert all(c[0] == "GET" for c in calls[:first_delete])        # сначала весь список, потом удаление
