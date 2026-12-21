"""Опыт 18.12.2026: закладки главы 2 в пути фрагмента руководства.

Независимая проверка: 12 вопросов, написанных по тексту главы 2 (не из dev и не из eval).
Эталон — чанки главы 2, которые относятся к нужной закладке (разметка закладок — та же,
что даёт `tab_labels`). Сравниваются два индекса с одинаковыми параметрами поиска:
`polygraphy_kb_base` (как у бота) и `polygraphy_kb_tabs` (RETRIEVAL__MANUAL_TAB_TITLES=true).

    RETRIEVAL__QDRANT_PATH= RETRIEVAL__QDRANT_URL=http://localhost:6333 \
        .venv/bin/python harness/results/tabs_20261218/tab_check.py
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from ingest.chunking import chunk_document
from ingest.documents import load_manual
from polybot.clients.qdrant_retriever import QdrantRetriever
from polybot.settings import Settings

QUESTIONS = [
    ("Макеты", "Как сделать, чтобы файлы макетов лежали на сетевом диске, а не раздували базу?"),
    ("Макеты", "Можно ли хранить макеты заказов на Яндекс Диске?"),
    ("Макеты", "Как раскладывать макеты по подпапкам внутри каталога заказа?"),
    ("Планирование", "Можно ли, чтобы фактический тираж операции подставлялся сам при планировании?"),
    ("Планирование", "Как запретить разбивать операцию на части при планировании загрузки?"),
    ("Флексопечать", "Где включается учёт экструзии для флексозаказов?"),
    ("Гофрокартон и гофроупаковка", "Где выбрать, как задаётся коэффициент гофрирования картона?"),
    ("Интеграция", "Как включить обмен с сервисом Web-to-Print?"),
    ("Значения по умолчанию", "Где задать минимальную сумму заказа, которая подставляется в расчёт?"),
    ("Сложный заказ", "Как включить автоматический расчёт толщины корешка книги?"),
    ("Нормирование", "Где выбрать способ списания бумаги при нормировании в квадратных метрах?"),
    ("Расчет полиграфических заказов", "Где настроить, как считается бонус менеджерам по заказам?"),
]


async def main() -> None:
    manual2 = next(d for d in load_manual() if d.doc_id == "manual:2")
    chunks = chunk_document(manual2, tab_titles=True)
    gold = {tab: {c.chunk_id for c in chunks if f"Закладка «{tab}»" in c.title_text}
            for tab, _ in QUESTIONS}
    out = {}
    for coll in ("polygraphy_kb_base", "polygraphy_kb_tabs"):
        cfg = Settings().retrieval.model_copy(update={"collection": coll})
        r = QdrantRetriever(cfg)
        rows = []
        for tab, q in QUESTIONS:
            found = await r.search(q, 5, [])
            ids = [c.chunk_id for c in found]
            rank = next((i for i, cid in enumerate(ids, 1) if cid in gold[tab]), None)
            rows.append({"tab": tab, "q": q, "rank": rank, "top5": ids,
                         "best": round(max((c.score for c in found), default=0), 3)})
        await r.close()
        out[coll] = rows
        hit = sum(1 for x in rows if x["rank"])
        mrr = sum(1 / x["rank"] for x in rows if x["rank"]) / len(rows)
        print(f"{coll}: hit@5 {hit}/{len(rows)}, MRR@5 {mrr:.3f}")
    for b, t in zip(out["polygraphy_kb_base"], out["polygraphy_kb_tabs"]):
        print(f"  {str(b['rank']):>4} → {str(t['rank']):<4} {b['tab']:32s} {b['q'][:60]}")
    Path(__file__).with_name("tab_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
