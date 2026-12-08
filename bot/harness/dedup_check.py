"""Проверка пересечений Dev ↔ Eval (design doc 7.3, 10.2, открытый вопрос 11).

Печатает только счётчики: тексты, id и классы кейсов eval не выводятся, чтобы проверка не
раскрыла eval до прогона. Что считается:

1. общий `split_group_id` (одна группа разделения попала в оба набора) — должно быть 0;
2. общий источник `origin` для реальных обращений (`omnidesk:…`, `MANUAL-…`, `FAQ-…`): тот же
   документ породил кейсы в обоих наборах — допустимо для синтетики по руководству/FAQ,
   но не для одного и того же обращения OmniDesk;
3. совпадение нормализованного текста вопроса (нижний регистр, только буквы и цифры);
4. почти-дубли: косинус по символьным 3-граммам ≥ порога (по умолчанию 0,9) — сравнивается
   только последнее сообщение пользователя.

    .venv/bin/python -m harness.dedup_check            # из папки bot/, eval не нужен флаг: тексты не печатаются
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter

from harness.run import SETS

WORD = re.compile(r"[0-9a-zа-яё]+")


def norm(text: str) -> str:
    return " ".join(WORD.findall(text.lower().replace("ё", "е")))


def grams(text: str) -> Counter:
    t = f" {norm(text)} "
    return Counter(t[i:i + 3] for i in range(len(t) - 2))


def cosine(a: Counter, b: Counter) -> float:
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def load(name: str) -> list[dict]:
    with SETS[name].open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.9)
    args = ap.parse_args()

    dev, ev = load("dev"), load("eval")
    groups = {c["split_group_id"] for c in dev} & {c["split_group_id"] for c in ev}

    def real_origin(c: dict) -> str | None:
        o = c.get("origin") or ""
        ref = o.split(":", 1)[1] if ":" in o else ""
        # только документ/обращение (MANUAL-3651, FAQ-12, номер OmniDesk), не категория синтетики
        return ref if re.fullmatch(r"[A-Z]+-\d+|\d+", ref) else None

    d_orig = Counter(real_origin(c) for c in dev if real_origin(c))
    e_orig = Counter(real_origin(c) for c in ev if real_origin(c))
    shared_orig = set(d_orig) & set(e_orig)
    shared_by_type = Counter(o.split("-", 1)[0] for o in shared_orig)

    d_text = {norm(c["input"]["user_message"]) for c in dev}
    exact = sum(norm(c["input"]["user_message"]) in d_text for c in ev)

    d_grams = [grams(c["input"]["user_message"]) for c in dev]
    near, best_hist = 0, Counter()
    near_types, near_same_origin = Counter(), 0
    for c in ev:
        g = grams(c["input"]["user_message"])
        sims = [cosine(g, x) for x in d_grams]
        i = max(range(len(sims)), key=sims.__getitem__)
        best = sims[i]
        best_hist[min(int(best * 10), 9) / 10] += 1
        if best >= args.threshold:
            near += 1
            near_types[c.get("origin_type")] += 1     # тип происхождения — категория, не текст
            near_same_origin += real_origin(c) is not None and real_origin(c) == real_origin(dev[i])

    print(f"dev {len(dev)} кейсов, eval {len(ev)} кейсов")
    print(f"1. общий split_group_id:                {len(groups)}")
    print(f"2. общий источник (документ/обращение): {len(shared_orig)}  по типу: {dict(shared_by_type)}")
    print(f"3. совпадает нормализованный вопрос:    {exact} кейсов eval")
    print(f"4. почти-дубли (3-граммы ≥ {args.threshold}):       {near} кейсов eval")
    print(f"   из них по типу происхождения eval: {dict(near_types)}; "
          f"с тем же документом/обращением, что у ближайшего dev: {near_same_origin}")
    print("   распределение лучшего сходства eval→dev: "
          + ", ".join(f"≥{k:.1f}: {v}" for k, v in sorted(best_hist.items())))


if __name__ == "__main__":
    main()
