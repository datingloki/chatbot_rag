"""Срок хранения трейсов Langfuse — 90 дней (C08, design doc 10.3), как у SQLite (`polybot.retention`).

В self-hosted Langfuse без лицензии настройки «data retention» нет (это функция платных тарифов
Cloud и Enterprise), поэтому старые трейсы удаляем через публичный API: сначала собираем id
трейсов старше срока, затем удаляем пачками. Вместе с трейсом Langfuse удаляет его observation
и оценки (👍/👎); удаление асинхронное — worker дочищает ClickHouse в течение нескольких минут.

    .venv/bin/python -m polybot.langfuse_retention            # сколько трейсов старше 90 дней
    .venv/bin/python -m polybot.langfuse_retention --apply    # удалить их

Ключи и адрес — `TRACING__*` из bot/.env. Запускать по расписанию вместе с `polybot.retention`
(12.2).
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from typing import Any

RETENTION_DAYS = 90
BATCH = 100


def expired_trace_ids(http: Any, base: str, cutoff: datetime) -> list[str]:
    ids, page = [], 1
    while True:
        r = http.get(f"{base}/traces", params={"toTimestamp": cutoff.isoformat(), "page": page,
                                               "limit": BATCH, "orderBy": "timestamp.asc"})
        r.raise_for_status()
        body = r.json()
        ids += [t["id"] for t in body["data"]]
        if page >= (body["meta"].get("totalPages") or 1):
            return ids
        page += 1


def clean_langfuse(http: Any, base: str, *, days: int = RETENTION_DAYS, apply: bool = False,
                   now: datetime | None = None) -> dict[str, Any]:
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=days)
    ids = expired_trace_ids(http, base, cutoff)
    deleted = 0
    if apply:
        for i in range(0, len(ids), BATCH):
            chunk = ids[i:i + BATCH]
            r = http.request("DELETE", f"{base}/traces", json={"traceIds": chunk})
            r.raise_for_status()
            deleted += len(chunk)
    return {"mode": "apply" if apply else "preview", "cutoff": cutoff.isoformat(timespec="seconds"),
            "expired_traces": len(ids), "deleted": deleted}


def main() -> None:
    import httpx

    from polybot.settings import Settings

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=RETENTION_DAYS)
    ap.add_argument("--apply", action="store_true", help="удалить трейсы старше срока")
    args = ap.parse_args()
    cfg = Settings().tracing
    if not cfg.public_key or not cfg.secret_key.get_secret_value():
        ap.error("нет TRACING__PUBLIC_KEY / TRACING__SECRET_KEY в bot/.env")
    with httpx.Client(auth=(cfg.public_key, cfg.secret_key.get_secret_value()), timeout=120) as http:
        result = clean_langfuse(http, f"{cfg.host}/api/public", days=args.days, apply=args.apply)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
