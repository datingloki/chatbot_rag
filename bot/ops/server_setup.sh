#!/bin/bash
# Установка бота на сервере (Ubuntu 24.04). Код уже лежит в /opt/chatbot_rag (ops/deploy.sh).
# Повторный запуск безопасен: обновляет зависимости и юниты.
#   sudo bash /opt/chatbot_rag/bot/ops/server_setup.sh            # установить, не запускать
#   sudo bash /opt/chatbot_rag/bot/ops/server_setup.sh --start    # установить и запустить
# Перед --start остановите бота на ноутбуке: с одним токеном может работать только один.
set -euo pipefail
APP=/opt/chatbot_rag
BOT=$APP/bot

[ "$(id -u)" = 0 ] || { echo "нужен sudo"; exit 1; }
[ -f "$BOT/.env" ] || { echo "нет $BOT/.env: запустите deploy.sh с --with-env"; exit 1; }
[ -d "$BOT/data/qdrant_local" ] || { echo "нет индекса $BOT/data/qdrant_local"; exit 1; }

apt-get update -q
DEBIAN_FRONTEND=noninteractive apt-get install -yq python3-venv curl
id polybot >/dev/null 2>&1 || useradd --system --home-dir "$APP" --shell /usr/sbin/nologin polybot

# Меньше 3 ГБ памяти — файл подкачки 2 ГБ: бот занимает до 1,3 ГБ, запас нужен на обновления.
if [ "$(awk '/MemTotal/ {print $2}' /proc/meminfo)" -lt 3000000 ] && [ -z "$(swapon --show --noheadings)" ] && [ ! -e /swapfile ]; then
  if fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile >/dev/null && swapon /swapfile; then
    echo '/swapfile none swap sw 0 0' >> /etc/fstab
  else
    rm -f /swapfile; echo "подкачку включить не удалось, продолжаю без неё"
  fi
fi

python3 -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' || { echo "нужен Python 3.12 (Ubuntu 24.04), здесь $(python3 -V)"; exit 1; }
[ -x "$BOT/.venv/bin/python" ] || python3 -m venv "$BOT/.venv"
"$BOT/.venv/bin/pip" install -q --no-cache-dir -r "$BOT/requirements.txt"
chown -R polybot:polybot "$APP"
chmod 600 "$BOT/.env"

echo "Связь (любой код, кроме 000, — сервер отвечает):"
for u in https://api.telegram.org https://ai.api.cloud.yandex.net/v1/models; do
  code=$(curl -4 -s -m 20 -o /dev/null -w '%{http_code}' "$u" || true)
  echo "  $u → $code"
  [ "$code" != 000 ] || BAD=1
done

if [ -d /run/systemd/system ]; then
  cp "$BOT"/ops/polybot.service "$BOT"/ops/polybot-watchdog.service "$BOT"/ops/polybot-watchdog.timer /etc/systemd/system/
  systemctl daemon-reload
  if [ "${1:-}" = --start ]; then
    [ -z "${BAD:-}" ] || { echo "Нет связи: бот не запущен."; exit 1; }
    systemctl enable polybot polybot-watchdog.timer
    systemctl restart polybot
    systemctl start polybot-watchdog.timer
    echo "Запущен. Состояние: systemctl status polybot; журнал: journalctl -u polybot -f"
  else
    echo "Установлен, не запущен. Запуск: sudo bash $BOT/ops/server_setup.sh --start"
  fi
fi
