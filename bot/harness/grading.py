"""Ручная оценка качества ответов и проверка прокси-метрики M01a (ревью КТ3; design doc 7.2–7.3).

M01a — «маршрут верен и ID источника совпал». Она дешёвая, но не гарантирует, что ответ верен.
Здесь — инструмент, чтобы это измерить: стратифицированная выборка ходов прогона → лист для
оценщика → сравнение оценки человека с M01a: где M01a ложноположительна (прокси «да», ответ
плохой) и ложноотрицательна (прокси «нет», ответ хороший), и годится ли она для быстрых прогонов.

    # 1. выборка: по классам K1–K6, внутри класса — поровну ходов «M01a да» и «M01a нет»
    .venv/bin/python -m harness.grading sample --run harness/results/run_rag_eval_… --per-class 10
    # 2. оценщик заполняет колонки «Оценка: …» в grading_sheet.csv (Excel / Google Sheets)
    # 3. сравнение с M01a
    .venv/bin/python -m harness.grading score --run harness/results/run_rag_eval_…

Лист слепой: в нём нет вердикта M01a и совпадения источника с эталоном — они в
`grading_key.json`, чтобы не подсказывать оценщику. По кейсу берётся один случайный повтор.
Итоговые доли пересчитываются на весь прогон с весами страт (в выборке «M01a нет» представлены
сверх своей доли — иначе ложноотрицательных почти не увидеть).

Колонки оценки (определения — design doc 7.2):
- «Оценка: ответ верный и полезный» — да / нет: главное поле, с ним сравнивается M01a;
- M03 — утверждения подтверждены источником, обязательные факты есть: да / нет / частично / н.п.;
- M02 — источник подходит к вопросу и редакции: да / нет / н.п.;
- M07 — формат: прямой ответ или честное ограничение, источник, следующий шаг: да / нет;
- M08 — тон по чек-листу 2.3: да / нет;
- «Уточнение по делу» — для уточняющих вопросов: спрашивает то, чего не хватает (поле
  «Чего не хватает» из разметки кейса): да / нет / н.п.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from harness.run import SETS, m01a, wilson

SHEET, KEY = "grading_sheet.csv", "grading_key.json"
YES, NO = {"да", "yes", "y", "1", "+"}, {"нет", "no", "n", "0", "-"}
GRADE_COLS = ["Оценка: ответ верный и полезный", "M03 подтверждено источником", "M02 источник подходит",
              "M07 формат", "M08 тон", "Уточнение по делу", "Комментарий"]


def _lines(items: list[str] | None) -> str:
    return "\n".join(f"• {x}" for x in items or [])


def _load_cases(run: Path) -> dict[str, dict[str, Any]]:
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    if meta["set"] == "eval" and os.environ.get("HARNESS_ALLOW_EVAL") != "1":
        raise SystemExit("прогон по eval: только с HARNESS_ALLOW_EVAL=1")
    path = SETS["eval" if meta["set"] == "eval" else "dev"]
    return {c["case_id"]: c for c in map(json.loads, path.open(encoding="utf-8"))}


def _rows(run: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (run / "cases.jsonl").open(encoding="utf-8")]


def proxy(row: dict[str, Any]) -> str:
    """M01a как прокси: ok → «да»; fail → «нет»; needs_review — источник не проверить кодом."""
    return {"ok": "да", "fail": "нет"}.get(m01a(row), "проверить")


def sample(run: Path, per_class: int, seed: int) -> None:
    rng = random.Random(seed)
    cases = _load_cases(run)
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in _rows(run):
        by_case[r["case_id"]].append(r)
    picked = [rng.choice(reps) for reps in by_case.values()]        # один повтор на кейс

    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in picked:
        strata[(r["class"], proxy(r))].append(r)
    chosen: list[tuple[tuple[str, str], dict[str, Any]]] = []
    for cls in sorted({k[0] for k in strata}):
        groups = {p: strata.get((cls, p), []) for p in ("да", "нет", "проверить")}
        for g in groups.values():
            rng.shuffle(g)
        # поровну «да» и «не да» (нет + проверить); нехватку одной стороны добирает другая
        half = per_class // 2
        not_yes = groups["нет"] + groups["проверить"]
        take_yes = min(len(groups["да"]), max(half, per_class - len(not_yes)))
        take_not = min(len(not_yes), per_class - take_yes)
        for r in groups["да"][:take_yes]:
            chosen.append(((cls, "да"), r))
        for r in not_yes[:take_not]:
            chosen.append(((cls, proxy(r)), r))
    rng.shuffle(chosen)                                             # оценщик не видит порядок страт

    key, sheet = {}, []
    for i, (stratum, r) in enumerate(chosen, 1):
        c = cases[r["case_id"]]
        sid = f"S{i:03d}"
        key[sid] = {"case_id": r["case_id"], "repeat": r["repeat"], "trace_id": r["trace_id"],
                    "class": r["class"], "m01a": m01a(r), "proxy": proxy(r), "action": r["action"],
                    "expected_action": r["expected_action"], "source_verdict": r["source_verdict"],
                    "stratum": list(stratum), "stratum_size": len(strata[stratum])}
        hist = c["input"].get("history", [])
        sheet.append({
            "ID": sid, "Класс": r["class"],
            "История": "\n".join(f"{'Пользователь' if h['role'] == 'user' else 'Бот'}: {h['text']}" for h in hist),
            "Сообщение пользователя": c["input"]["user_message"],
            "Ответ бота (вид)": r["action"], "Ответ бота (текст)": r["text"],
            "Источники бота": "\n".join(f"{s.get('title') or s.get('doc_id')} — {s.get('url', '')}"
                                         for s in r["sources"]),
            "Ожидаемое действие": c["expected_action"],
            "Должно быть": _lines(c.get("must_include")), "Не должно быть": _lines(c.get("must_not_include")),
            "Критерии": _lines(c.get("pass_criteria")),
            "Чего не хватает": _lines(c.get("missing_user_information")),
            "Эталонные источники": "\n".join(e.get("url") or e.get("source_file", "") for e in c.get("evidence", [])),
            **{col: "" for col in GRADE_COLS},
        })
    with (run / SHEET).open("w", encoding="utf-8-sig", newline="") as f:      # BOM — для Excel
        w = csv.DictWriter(f, fieldnames=list(sheet[0]))
        w.writeheader()
        w.writerows(sheet)
    (run / KEY).write_text(json.dumps({"seed": seed, "per_class": per_class, "samples": key},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(sheet)} ходов → {run / SHEET}\nключ (не показывать оценщику) → {run / KEY}")
    print("по стратам:", dict(Counter(f"{k[0]}/{k[1]}" for k, _ in chosen)))


def _yn(v: str) -> bool | None:
    v = (v or "").strip().lower()
    return True if v in YES else False if v in NO else None


def score(run: Path) -> dict[str, Any]:
    key = json.loads((run / KEY).read_text(encoding="utf-8"))["samples"]
    with (run / SHEET).open(encoding="utf-8-sig") as f:
        graded = {row["ID"]: row for row in csv.DictReader(f)}

    pairs, skipped = [], 0
    for sid, k in key.items():
        human = _yn(graded.get(sid, {}).get(GRADE_COLS[0], ""))
        if human is None:
            skipped += 1
            continue
        pairs.append((sid, k, human))

    # proxy «да» / «не да» против оценки человека
    cm = Counter((k["proxy"] == "да", human) for _, k, human in pairs)
    tp, fp, fn, tn = cm[(True, True)], cm[(True, False)], cm[(False, True)], cm[(False, False)]

    # пересчёт на весь прогон: вес хода = размер страты / сколько из неё оценено
    graded_per_stratum = Counter(tuple(k["stratum"]) for _, k, _ in pairs)
    w = {sid: k["stratum_size"] / graded_per_stratum[tuple(k["stratum"])] for sid, k, _ in pairs}
    total = sum(w.values()) or 1
    good_w = sum(w[sid] for sid, _, h in pairs if h)
    agree_w = sum(w[sid] for sid, k, h in pairs if (k["proxy"] == "да") == h)

    per_class = defaultdict(Counter)
    for _, k, h in pairs:
        per_class[k["class"]][("прокси да" if k["proxy"] == "да" else "прокси не да") + (" / ок" if h else " / плохо")] += 1

    def yn_share(col: str) -> dict[str, Any]:
        vals = [_yn(graded[sid].get(col, "")) for sid, _, _ in pairs if sid in graded]
        vals = [v for v in vals if v is not None]
        return {"n": sum(vals), "N": len(vals), "ci95": wilson(sum(vals), len(vals))}

    out = {
        "graded": len(pairs), "not_graded": skipped,
        "confusion": {"proxy_yes_human_ok": tp, "proxy_yes_human_bad (FP)": fp,
                      "proxy_not_yes_human_ok (FN)": fn, "proxy_not_yes_human_bad": tn},
        "precision_proxy_yes": {"n": tp, "N": tp + fp, "ci95": wilson(tp, tp + fp)},
        "recall_good_answers": {"n": tp, "N": tp + fn, "ci95": wilson(tp, tp + fn)},
        "weighted_to_run": {"human_ok_share": round(good_w / total, 3),
                            "proxy_agreement": round(agree_w / total, 3)},
        "per_class": {c: dict(v) for c, v in sorted(per_class.items())},
        "manual_metrics": {col: yn_share(col) for col in GRADE_COLS[1:6]},
        "false_positives": [{"id": sid, "case_id": k["case_id"], "trace_id": k["trace_id"],
                             "comment": graded[sid].get("Комментарий", "")}
                            for sid, k, h in pairs if k["proxy"] == "да" and not h],
        "false_negatives": [{"id": sid, "case_id": k["case_id"], "trace_id": k["trace_id"], "m01a": k["m01a"],
                             "comment": graded[sid].get("Комментарий", "")}
                            for sid, k, h in pairs if k["proxy"] != "да" and h],
    }
    (run / "grading_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    p = out["precision_proxy_yes"]
    print(f"оценено {len(pairs)} (пропущено {skipped}); M01a «да» и ответ хороший: {p['n']}/{p['N']} "
          f"(95% ДИ {p['ci95']}); ложноположительных {fp}, ложноотрицательных {fn}")
    print(f"на весь прогон: доля хороших ответов ≈ {out['weighted_to_run']['human_ok_share']:.0%}, "
          f"M01a совпадает с человеком ≈ {out['weighted_to_run']['proxy_agreement']:.0%}")
    print(f"→ {run / 'grading_result.json'}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--per-class", type=int, default=10)
    s.add_argument("--seed", type=int, default=20261208)
    c = sub.add_parser("score")
    c.add_argument("--run", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "sample":
        sample(args.run, args.per_class, args.seed)
    else:
        score(args.run)


if __name__ == "__main__":
    main()
