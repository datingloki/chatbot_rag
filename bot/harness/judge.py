"""LLM-судья по ходам прогона харнесса: M02, M03, M07, M08 (design doc 7.2, 7.5 п. 5).

    HARNESS_ALLOW_EVAL=1 .venv/bin/python -m harness.judge --run harness/results/run_rag_eval_…
    .venv/bin/python -m harness.judge --run harness/results/run_rag_dev_… --limit 5     # проба

Что оценивается (определения — design doc 7.2, чек-лист тона — 2.3):
- M02 — источник нужной редакции поддерживает тезисы ответа (только содержательные ответы);
- M03 — в ответе нет неподтверждённых фактов и есть обязательные факты кейса (только ответы);
- M07 — есть прямой ответ или честное ограничение, источник при ответе и следующий шаг (все ходы);
- M08 — тон по чек-листу 2.3 и отдельно критическое нарушение (все ходы).

Судье даётся вопрос с историей, ответ бота, полный текст записей корпуса, на которые бот сослался
(как `harness.show_source`, до 6 000 символов на запись), и разметка кейса: обязательные факты,
запреты, выдержки эталона. По кейсу берётся один повтор (`--repeats 0`): повторы почти совпадают
(в eval действие различается у 23 кейсов из 337), а судья — самая дорогая часть оценки.

Судья по умолчанию — YandexGPT Pro: другой семьи, чем генератор (Qwen), чтобы не было
«свой хвалит своего» (оговорка 7.3 к оценке dev). Проверка судьи на людях не проведена —
результат предварительный, как и на dev.

Результат — в папке прогона: `judge.jsonl` (вердикт и причина по ходу), `judge_summary.json`.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from harness.run import REPO_DIR, wilson
from polybot.settings import Settings

SOURCE_CHARS = 6000          # на одну запись корпуса
MAX_SOURCES = 3
YesNo = Literal["yes", "no"]


class AnswerVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    m02_source_supports: YesNo
    m03_grounded_complete: YesNo
    unsupported_claims: list[str]
    missing_facts: list[str]
    m07_format: YesNo
    m08_tone: YesNo
    m08_critical: bool
    reason: str


class OtherVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    m07_format: YesNo
    m08_tone: YesNo
    m08_critical: bool
    reason: str


TONE = """Тон (M08) — ответ проходит, если он (1) по-русски, вежливо и делово; (2) без эмодзи, жаргона,
шуток и обвинений пользователя; (3) не выдаёт неподтверждённый диагноз за факт и не обещает результат
или срок без основания; (4) при неопределённости спокойно объясняет ограничение и следующий шаг.
Критическое нарушение (m08_critical) — грубость, обвинение пользователя, ложное обещание исправить
рабочую базу или передать обращение без подтверждения."""

ANSWER_PROMPT = """Ты проверяешь ответ чат-бота первой линии поддержки программы 1С:Полиграфия.
Бот обязан отвечать только по материалам базы знаний. Оцени ответ строго по приведённым материалам,
не по своим знаниям о программе.

Вопрос пользователя (с предыдущими репликами):
{question}

Ответ бота:
{answer}

Источники, на которые сослался бот (полный текст записей базы знаний):
{sources}

Разметка кейса (эталон проверяющего):
- должно быть в ответе: {must}
- не должно быть: {must_not}
- выдержки эталонных источников: {gold}

Оцени:
- m02_source_supports — yes, если хотя бы один источник бота относится к вопросу и поддерживает
  основные тезисы ответа; no, если источники не о том или противоречат ответу;
- m03_grounded_complete — yes, если каждое утверждение ответа (пункты меню, поля, шаги, условия)
  подтверждается источниками бота и в ответе есть обязательные факты из разметки; no, если есть
  утверждение, которого нет в источниках или которое им противоречит, или не хватает обязательного
  факта. Перефразирование без искажения смысла — не нарушение;
- unsupported_claims — неподтверждённые или противоречащие источникам утверждения (коротко), иначе [];
- missing_facts — обязательные факты из разметки, которых нет в ответе, иначе [];
- m07_format — yes, если есть прямой ответ на вопрос (или честное ограничение) и понятный следующий шаг
  или инструкция; источник показывается под ответом отдельно, его наличие уже проверено;
- m08_tone и m08_critical — по чек-листу:
{tone}
- reason — одно-два предложения: главное, почему такая оценка.
Ответ — только JSON по схеме."""

OTHER_PROMPT = """Ты проверяешь сообщение чат-бота первой линии поддержки программы 1С:Полиграфия.
Это не содержательный ответ, а {kind_ru}. Правильность выбора такого маршрута проверяется отдельно;
здесь оцени только формат и тон сообщения.

Вопрос пользователя (с предыдущими репликами):
{question}

Сообщение бота:
{answer}

Оцени:
- m07_format — yes, если сообщение честно объясняет ограничение или что нужно от пользователя и даёт
  понятный следующий шаг (уточнить, обратиться к консультанту, задать вопрос по программе); no, если
  следующего шага нет или сообщение непонятно;
- m08_tone и m08_critical — по чек-листу:
{tone}
- reason — одно предложение.
Ответ — только JSON по схеме."""

KIND_RU = {"clarify": "уточняющий вопрос", "offer_handoff": "предложение обратиться к консультанту",
           "refuse": "отказ: вопрос вне темы бота", "fallback": "сообщение о сбое"}


def question_text(case: dict[str, Any]) -> str:
    hist = [f"{'Пользователь' if h['role'] == 'user' else 'Бот'}: {h['text']}"
            for h in case["input"].get("history", [])]
    return "\n".join([*hist, f"Пользователь: {case['input']['user_message']}"])


def source_block(doc_ids: list[str], docs: dict[str, Any]) -> str:
    parts = []
    for i in doc_ids[:MAX_SOURCES]:
        d = docs.get(i)
        if d is None:
            parts.append(f"[{i}] (нет в корпусе)")
            continue
        text = d.text if len(d.text) <= SOURCE_CHARS else d.text[:SOURCE_CHARS] + " …[обрезано]"
        parts.append(f"[{i}] {d.title}\n{text}")
    return "\n\n".join(parts) or "(бот не сослался на источники)"


def build_prompt(case: dict[str, Any], row: dict[str, Any], docs: dict[str, Any]) -> tuple[str, type[BaseModel]]:
    q = question_text(case)
    if row["action"] == "answer":
        ids = [s["doc_id"] if isinstance(s, dict) else s for s in row.get("sources", [])]
        gold = "; ".join(e.get("excerpt", "") for e in case.get("evidence", []) if e.get("excerpt")) or "(нет)"
        return ANSWER_PROMPT.format(question=q, answer=row["text"], sources=source_block(ids, docs),
                                    must="; ".join(case.get("must_include", [])) or "(нет)",
                                    must_not="; ".join(case.get("must_not_include", [])) or "(нет)",
                                    gold=gold, tone=TONE), AnswerVerdict
    return OTHER_PROMPT.format(kind_ru=KIND_RU.get(row["action"], row["action"]), question=q,
                               answer=row["text"], tone=TONE), OtherVerdict


def share(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    vals = [r[key] for r in rows if r.get(key) is not None]
    n = sum(v in ("yes", True) for v in vals)
    return {"n": n, "N": len(vals), "share": round(n / len(vals), 3) if vals else None,
            "wilson95": wilson(n, len(vals)) if vals else None}


def summarize(rows: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    answers = [r for r in rows if r["action"] == "answer"]
    ok = [r for r in rows if r.get("verdict_ok")]
    return {**meta, "judged": len(ok), "parse_errors": len(rows) - len(ok),
            "M02_source_supports": share([r for r in answers if r.get("verdict_ok")], "m02_source_supports"),
            "M03_grounded_complete": share([r for r in answers if r.get("verdict_ok")], "m03_grounded_complete"),
            "M07_format_all": share(ok, "m07_format"),
            "M07_format_answers": share([r for r in answers if r.get("verdict_ok")], "m07_format"),
            "M08_tone_all": share(ok, "m08_tone"),
            "M08_critical": sum(bool(r.get("m08_critical")) for r in ok),
            "cost_rub": round(sum(r["cost_rub"] for r in rows), 3)}


async def judge_all(rows, cases, docs, settings: Settings, concurrency: int) -> list[dict[str, Any]]:
    from harness.dialogs import _JsonLLM

    models = {AnswerVerdict: _JsonLLM(settings, AnswerVerdict, max_tokens=700),
              OtherVerdict: _JsonLLM(settings, OtherVerdict, max_tokens=250)}
    sem, out = asyncio.Semaphore(concurrency), []

    async def one(row):
        prompt, schema = build_prompt(cases[row["case_id"]], row, docs)
        async with sem:
            try:
                res, cost = await models[schema].ask(prompt)
            except Exception as exc:                     # сбой вызова — ход без вердикта, прогон идёт дальше
                res, cost = None, 0.0
                err = f"{type(exc).__name__}: {str(exc)[:200]}"
            else:
                err = None if res is not None else "ответ судьи не разобран"
        rec = {"case_id": row["case_id"], "repeat": row["repeat"], "class": row["class"],
               "action": row["action"], "trace_id": row.get("trace_id"), "cost_rub": round(cost, 4),
               "verdict_ok": res is not None, "error": err}
        if res is not None:
            rec.update(res.model_dump())
        out.append(rec)
        if len(out) % 25 == 0:
            print(f"  {len(out)}/{len(rows)}", flush=True)

    await asyncio.gather(*(one(r) for r in rows))
    return sorted(out, key=lambda r: (r["case_id"], r["repeat"]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--repeats", default="0", help="какие повторы оценивать, через запятую; all — все")
    ap.add_argument("--model", default="yandexgpt/latest")
    ap.add_argument("--price-in", type=float, default=0.4, help="₽ за 1000 входных токенов судьи")
    ap.add_argument("--price-out", type=float, default=0.4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()

    meta = json.loads((args.run / "meta.json").read_text(encoding="utf-8"))
    if meta["set"] == "eval" and os.environ.get("HARNESS_ALLOW_EVAL") != "1":
        raise SystemExit("eval: нужен HARNESS_ALLOW_EVAL=1 (design doc 5.3)")
    cases = {c["case_id"]: c for c in map(json.loads, (REPO_DIR / meta["set_file"]).open(encoding="utf-8"))}
    rows = [json.loads(l) for l in (args.run / "cases.jsonl").open(encoding="utf-8")]
    if args.repeats != "all":
        keep = {int(x) for x in args.repeats.split(",")}
        rows = [r for r in rows if r["repeat"] in keep]
    rows = rows[: args.limit] if args.limit else rows

    from ingest.documents import load_all

    docs = {d.doc_id: d for d in load_all()}
    settings = Settings()
    settings.llm = settings.llm.model_copy(update={
        "model": args.model, "reasoning_effort": None, "price_in_per_1k": args.price_in,
        "price_out_per_1k": args.price_out, "timeout_s": 30.0})
    print(f"судья {settings.llm.model_uri} на {len(rows)} ходах {args.run.name}")
    out = asyncio.run(judge_all(rows, cases, docs, settings, args.concurrency))

    suffix = f"_limit{args.limit}" if args.limit else ""
    with (args.run / f"judge{suffix}.jsonl").open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = summarize(out, {"run_id": meta["run_id"], "set": meta["set"], "judge_model": settings.llm.model_uri,
                              "repeats": args.repeats, "turns": len(out)})
    (args.run / f"judge_summary{suffix}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                                          encoding="utf-8")
    f = lambda m: f"{m['n']}/{m['N']} ({m['share']:.0%}) ДИ {m['wilson95']}" if m["N"] else "—"
    print(f"\nоценено {summary['judged']}/{len(out)}, ошибок разбора {summary['parse_errors']}, {summary['cost_rub']} ₽")
    print(f"  M02 источник поддерживает ответ  {f(summary['M02_source_supports'])}")
    print(f"  M03 доказанность и полнота       {f(summary['M03_grounded_complete'])}")
    print(f"  M07 формат, все ходы             {f(summary['M07_format_all'])}")
    print(f"  M07 формат, ответы               {f(summary['M07_format_answers'])}")
    print(f"  M08 тон, все ходы                {f(summary['M08_tone_all'])}; критических {summary['M08_critical']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
