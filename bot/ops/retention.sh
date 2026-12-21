#!/bin/sh
# Срок хранения 90 дней (C08) для внешних журналов, где лежат тексты пользователей:
#   SQLite бота (журнал, сессии, черновики) чистит сам бот — при запуске и раз в сутки
#   (polybot.retention.retention_loop, STORAGE__RETENTION_*), здесь её нет;
#   трейсы Langfuse (промпты, ответы, оценки) — polybot.langfuse_retention;
#   сырые события Langfuse в MinIO (events/) — `mc rm --older-than`: удаление трейса через API
#   убирает events/<проект>/trace/<id>, но НЕ пачки OTel в events/otel/<проект>/ГГГГ/ММ/ДД, где
#   лежат те же промпты и ответы (проверено 08.12.2026 на трейсе-метке);
#   JSON-лог бота ротирует сам (TimedRotatingFileHandler, 90 файлов) — здесь не нужен.
# Запуск по cron раз в сутки (см. bot/README.md, «Наблюдаемость»); бот останавливать не нужно.
set -eu
cd "$(dirname "$0")/.."
PY=.venv/bin/python

$PY -m polybot.langfuse_retention --apply
docker compose --profile observability exec -T \
  -e MC_HOST_l="http://minio:${LANGFUSE_MINIO_PASSWORD:-miniosecret}@localhost:9000" minio \
  mc rm --recursive --force --older-than 90d l/langfuse/events/
