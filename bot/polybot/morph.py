"""Один морфоанализатор pymorphy3 на процесс: маскирование ПДн и BM25 поиска пользовались
разными экземплярами, и словари грузились дважды — внутри первого хода пользователя (ревью п. 9).
Загрузка — в `Bot.warm_up()` при старте."""
from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def morph():
    import pymorphy3

    return pymorphy3.MorphAnalyzer()
