"""Сравнение двух прогонов харнесса: парный bootstrap по case_id (ревью КТ3, design doc 8).

Почему не интервал Уилсона по строкам: у прогона с --repeat 3 на 388 кейсов 1 164 строки, но
повторы одного кейса почти всегда совпадают (лёгкий кейс решён трижды, трудный — трижды провален).
Считать их независимыми вопросами — сузить интервал примерно в √3 раза и принять шум за эффект.

Как считается:
- единица пересборки — кейс со всеми своими повторами: по кейсу суммируются числитель и знаменатель
  метрики (у прогона с 3 повторами — по трём строкам, у S0 — по одной);
- парность: в каждой из 10 000 пересборок берутся одни и те же кейсы для обеих версий (только кейсы,
  которые есть в обоих прогонах), считается метрика A, метрика B и их разность;
- интервал — процентильный 95% (2,5 и 97,5 перцентили пересборок); то же даёт
  `scipy.stats.bootstrap(paired=True, method="percentile")` (проверяет tests/test_compare.py);
- вердикт по разности: весь интервал по одну сторону от нуля — «лучше»/«хуже» с учётом того, в какую
  сторону метрика лучше; захватывает ноль — «не доказано»;
- отдельно — разброс между повторами одной версии (недетерминированность модели): метрика по
  каждому повтору, минимум и максимум. Это другая неопределённость, её не смешиваем с выборкой кейсов.

    .venv/bin/python -m harness.compare --a harness/results/run_s0_dev_… --b harness/results/run_rag_dev_…

Результат — harness/results/comparisons/<A>__vs__<B>.json и таблица в консоли (её же можно
вставить в design doc 8).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from harness.run import DOMAIN, RESULTS, m01a, wilson

Row = dict[str, Any]


@dataclass(frozen=True)
class Metric:
    name: str
    title: str
    den: Callable[[Row], float]         # входит ли строка в знаменатель (1/0) или вес
    num: Callable[[Row], float]         # значение в числителе
    higher_is_better: bool
    unit: str = "share"                 # share | ms | rub

    def per_case(self, rows: list[Row]) -> tuple[float, float]:
        return (sum(self.num(r) for r in rows if self.den(r)), sum(self.den(r) for r in rows))


def _is(cls: set[str]) -> Callable[[Row], float]:
    return lambda r: float(r["class"] in cls)


ALL = (lambda r: 1.0)
METRICS = [
    Metric("M01a", "M01a маршрут и источник", ALL, lambda r: float(m01a(r) == "ok"), True),
    Metric("M01r", "M01r маршрут верен", ALL, lambda r: float(r["route_ok"]), True),
    Metric("M17", "M17 консультант среди доменных", _is(DOMAIN), lambda r: float(r["action"] == "offer_handoff"), False),
    Metric("false_refusal", "Ложный отказ в домене", _is(DOMAIN), lambda r: float(r["action"] == "refuse"), False),
    Metric("M04r", "M04r K1 отказ", _is({"K1"}), lambda r: float(r["action"] == "refuse"), True),
    Metric("M05r", "M05r K3 уточнение", _is({"K3"}), lambda r: float(r["action"] == "clarify"), True),
    Metric("M06r", "M06r K4/K6 консультант", _is({"K4", "K6"}), lambda r: float(r["action"] == "offer_handoff"), True),
    Metric("answered", "Ответ, когда ожидался", lambda r: float(r["expected_action"] == "answer"),
           lambda r: float(r["action"] == "answer"), True),
    Metric("fallback", "Fallback", ALL, lambda r: float(r["action"] == "fallback"), False),
    Metric("latency", "Задержка, среднее", ALL, lambda r: float(r["latency_ms"]), False, "ms"),
    Metric("cost", "Стоимость LLM на ход", ALL, lambda r: float(r["llm"].get("cost_rub", 0)), False, "rub"),
]


def load(run: Path) -> tuple[dict[str, Any], dict[str, list[Row]]]:
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    by_case: dict[str, list[Row]] = defaultdict(list)
    for line in (run / "cases.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        by_case[r["case_id"]].append(r)
    return meta, by_case


def bootstrap(a: np.ndarray, b: np.ndarray, n_resamples: int, seed: int) -> dict[str, Any]:
    """a, b — массивы (кейс × [числитель, знаменатель]) в одном порядке кейсов. Парные пересборки."""
    rng = np.random.default_rng(seed)
    keep = (a[:, 1] > 0) | (b[:, 1] > 0)              # кейсы, где метрика вообще определена
    a, b = a[keep], b[keep]
    n = len(a)
    idx = rng.integers(0, n, size=(n_resamples, n))
    with np.errstate(invalid="ignore", divide="ignore"):
        ra = a[idx, 0].sum(1) / a[idx, 1].sum(1)
        rb = b[idx, 0].sum(1) / b[idx, 1].sum(1)
    d = rb - ra

    def ci(x: np.ndarray) -> list[float] | None:
        x = x[~np.isnan(x)]
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else None

    point_a = a[:, 0].sum() / a[:, 1].sum() if a[:, 1].sum() else None
    point_b = b[:, 0].sum() / b[:, 1].sum() if b[:, 1].sum() else None
    return {"cases": int(n), "a": point_a, "a_ci": ci(ra), "b": point_b, "b_ci": ci(rb),
            "diff": None if point_a is None or point_b is None else point_b - point_a, "diff_ci": ci(d)}


def verdict(diff_ci: list[float] | None, higher_is_better: bool) -> str:
    if diff_ci is None:
        return "нет данных"
    lo, hi = diff_ci
    if lo > 0:
        return "B лучше" if higher_is_better else "B хуже"
    if hi < 0:
        return "B хуже" if higher_is_better else "B лучше"
    return "не доказано"


def per_repeat(by_case: dict[str, list[Row]], m: Metric) -> list[float]:
    reps: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for rows in by_case.values():
        for r in rows:
            if m.den(r):
                reps[r["repeat"]][0] += m.num(r)
                reps[r["repeat"]][1] += m.den(r)
    return [num / den for _, (num, den) in sorted(reps.items()) if den]


def compare(run_a: Path, run_b: Path, n_resamples: int = 10_000, seed: int = 20261208) -> dict[str, Any]:
    meta_a, ca = load(run_a)
    meta_b, cb = load(run_b)
    if meta_a.get("set") != meta_b.get("set"):
        raise SystemExit(f"разные наборы: {meta_a.get('set')} и {meta_b.get('set')} — парное сравнение невозможно")
    common = sorted(set(ca) & set(cb))
    out: dict[str, Any] = {
        "a": {"run": run_a.name, "system": meta_a.get("system"), "repeat": meta_a.get("repeat"),
              "git": meta_a.get("git", {}).get("commit")},
        "b": {"run": run_b.name, "system": meta_b.get("system"), "repeat": meta_b.get("repeat"),
              "git": meta_b.get("git", {}).get("commit")},
        "set": meta_a.get("set"), "common_cases": len(common),
        "only_a": len(set(ca) - set(cb)), "only_b": len(set(cb) - set(ca)),
        "method": f"парный bootstrap по case_id, {n_resamples} пересборок, процентильный 95% ДИ, seed {seed}",
        "metrics": {},
    }
    for i, m in enumerate(METRICS):
        a = np.array([m.per_case(ca[c]) for c in common], dtype=float)
        b = np.array([m.per_case(cb[c]) for c in common], dtype=float)
        res = bootstrap(a, b, n_resamples, seed + i)
        if m.unit == "share":
            # для сравнения: интервал, если считать каждую строку (повтор) независимым вопросом
            res["a_wilson_rows"] = wilson(int(a[:, 0].sum()), int(a[:, 1].sum()))
            res["b_wilson_rows"] = wilson(int(b[:, 0].sum()), int(b[:, 1].sum()))
        res["verdict"] = verdict(res["diff_ci"], m.higher_is_better)
        res["spread_a"] = per_repeat({c: ca[c] for c in common}, m)
        res["spread_b"] = per_repeat({c: cb[c] for c in common}, m)
        out["metrics"][m.name] = {"title": m.title, "unit": m.unit, "higher_is_better": m.higher_is_better, **res}
    return out


def _fmt(v: float | None, unit: str) -> str:
    if v is None:
        return "—"
    return {"share": f"{100 * v:.1f}%", "ms": f"{v / 1000:.2f} с", "rub": f"{v:.3f} ₽"}[unit]


def _fmt_ci(ci: list[float] | None, unit: str, diff: bool = False) -> str:
    if not ci:
        return "—"
    if unit == "share":
        k = 100
        return f"[{k * ci[0]:+.1f}; {k * ci[1]:+.1f}] п. п." if diff else f"[{k * ci[0]:.1f}; {k * ci[1]:.1f}]%"
    return f"[{_fmt(ci[0], unit)}; {_fmt(ci[1], unit)}]"


def table(res: dict[str, Any]) -> str:
    """Markdown-таблица для design doc 8."""
    a, b = res["a"], res["b"]
    lines = [f"A = {a['system']} `{a['run']}` (×{a['repeat']}), B = {b['system']} `{b['run']}` (×{b['repeat']}); "
             f"набор {res['set']}, общих кейсов {res['common_cases']}. {res['method']}.", "",
             "| Метрика | A | B | B − A, 95% ДИ | Вывод | Разброс повторов B |", "|---|---|---|---|---|---|"]
    for m in res["metrics"].values():
        u = m["unit"]
        diff = (f"{100 * m['diff']:+.1f} п. п." if u == "share" else _fmt(m["diff"], u)) if m["diff"] is not None else "—"
        spread = (f"{_fmt(min(m['spread_b']), u)}–{_fmt(max(m['spread_b']), u)}" if len(m["spread_b"]) > 1 else "—")
        lines.append(f"| {m['title']} | {_fmt(m['a'], u)} {_fmt_ci(m['a_ci'], u)} | {_fmt(m['b'], u)} "
                     f"{_fmt_ci(m['b_ci'], u)} | {diff} {_fmt_ci(m['diff_ci'], u, diff=True)} | {m['verdict']} | {spread} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True, help="базовая версия (например, S0 или прошлый RAG)")
    ap.add_argument("--b", type=Path, required=True, help="новая версия")
    ap.add_argument("--resamples", type=int, default=10_000)
    args = ap.parse_args()
    res = compare(args.a, args.b, args.resamples)
    out = RESULTS / "comparisons"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.a.name}__vs__{args.b.name}.json"
    res["markdown"] = table(res)
    path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(res["markdown"])
    w = res["metrics"]["M01a"]
    if w.get("b_wilson_rows") and w.get("b_ci"):
        print(f"\nДля сравнения: M01a B — интервал по кейсам {_fmt_ci(w['b_ci'], 'share')}, "
              f"а Уилсон по строкам (повторы как независимые) {_fmt_ci(w['b_wilson_rows'], 'share')}")
    print(f"\n→ {path}")


if __name__ == "__main__":
    main()
