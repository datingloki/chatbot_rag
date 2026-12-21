#!/bin/bash
# Копирует код, индекс и модель с ноутбука на сервер (в том числе незакоммиченные правки).
#   bash bot/ops/deploy.sh user@IP --with-env    # первый раз: вместе с bot/.env (ключи)
#   bash bot/ops/deploy.sh user@IP               # обновление: .env на сервере не трогается
# Диалоги (SQLite, логи), eval, результаты прогонов и defense/ не копируются.
# Локальный Qdrant нельзя копировать при работающем боте: остановите его на ноутбуке.
set -euo pipefail
HOST=${1:?использование: deploy.sh user@IP [--with-env]}
cd "$(dirname "$0")/../.."
if pgrep -f 'polybot[.]telegram_bot' >/dev/null; then echo "Бот запущен на этом компьютере: остановите его"; exit 1; fi

ENV_RULE=(--exclude '/bot/.env')
if [ "${2:-}" = --with-env ]; then ENV_RULE=(); fi
# под root sudo не нужен (в минимальных образах его может не быть)
SUDO=$(ssh "$HOST" '[ "$(id -u)" = 0 ] || echo sudo')
ssh "$HOST" "$SUDO mkdir -p /opt/chatbot_rag && (command -v rsync >/dev/null || ($SUDO apt-get update -q && $SUDO apt-get install -yq rsync))"
rsync -rltz ${ENV_RULE[@]+"${ENV_RULE[@]}"} \
  --include '/bot/' --include '/bot/data/' --include '/bot/data/qdrant_local/***' \
  --include '/bot/data/*.manifest.json' --exclude '/bot/data/*' \
  --exclude '.venv/' --exclude '__pycache__/' --exclude '.pytest_cache/' --exclude '.DS_Store' \
  --exclude '/bot/harness/results/' --exclude '.lock' \
  --include '/bot/***' --include '/domain_classifier/***' --include '/knowledge base/***' --exclude '*' \
  --rsync-path "${SUDO:+$SUDO }rsync" ./ "$HOST:/opt/chatbot_rag/"
echo "Скопировано. Дальше на сервере под root: bash /opt/chatbot_rag/bot/ops/server_setup.sh"
