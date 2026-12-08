#!/bin/sh
# Срок хранения 90 дней (C08) для всего, где лежат тексты пользователей:
#   SQLite бота (журнал, сессии, черновики) — polybot.retention;
#   трейсы Langfuse (промпты, ответы, оценки) — polybot.langfuse_retention;
#   сырые события Langfuse в MinIO (events/) — `mc rm --older-than`: удаление трейса через API
#   убирает events/<проект>/trace/<id>, но НЕ пачки OTel в events/otel/<проект>/ГГГГ/ММ/ДД, где
#   лежат те же промпты и ответы (проверено 08.12.2026 на трейсе-метке);
#   JSON-лог бота ротирует сам (TimedRotatingFileHandler, 90 файлов) — здесь не нужен.
# Запуск по cron раз в сутки (см. bot/README.md, «Наблюдаемость»). Очистка SQLite с --apply
# требует остановленного бота: скрипт останавливает и запускает сервис, если задан POLYBOT_SERVICE.
set -eu
cd "$(dirname "$0")/.."
PY=.venv/bin/python
DB=${POLYBOT_DB:-data/polybot.sqlite3}

if [ -n "${POLYBOT_SERVICE:-}" ]; then
  systemctl stop "$POLYBOT_SERVICE"
  trap 'systemctl start "$POLYBOT_SERVICE"' EXIT       # бот поднимается и при сбое очистки
fi

[ -f "$DB" ] && $PY -m polybot.retention "$DB" --apply
$PY -m polybot.langfuse_retention --apply
docker compose --profile observability exec -T \
  -e MC_HOST_l="http://minio:${LANGFUSE_MINIO_PASSWORD:-miniosecret}@localhost:9000" minio \
  mc rm --recursive --force --older-than 90d l/langfuse/events/
