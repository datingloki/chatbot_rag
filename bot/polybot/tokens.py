"""Оценка числа токенов без токенайзера провайдера (design doc 4.4; ревью КТ3: «ограничивайте
полный контекст генерации в токенах, а не только части в символах»).

Токенайзер Qwen локально не грузим (лишняя зависимость и загрузка), а оценка нужна для двух
вещей: бюджет промпта (`LimitSettings.prompt_max_tokens`) и оценка сверху стоимости попыток,
по которым провайдер не вернул токены. Калибровка 08.12.2026: 11 реальных промптов dev
(6,5–8,7 тыс. символов) — 3,29–3,79 символа на токен (медиана 3,59) по `prompt_tokens` из
ответов API. Берём 3,0: оценка завышает число токенов на 10–25 %, поэтому бюджет не будет
превышен незаметно, а стоимость неизвестных попыток не будет занижена.
"""
from __future__ import annotations

import math

CHARS_PER_TOKEN = 3.0


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def estimate_messages(messages: list[dict[str, str]]) -> int:
    return sum(estimate_tokens(m["content"]) for m in messages) + 4 * len(messages)   # служебные токены ролей
