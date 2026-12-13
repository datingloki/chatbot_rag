"""Узлы RAG: поиск, проверка опоры, генерация (единственный вызов LLM), проверка ответа."""
from __future__ import annotations

import hashlib
import re
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, StrictStr, ValidationError

from polybot import attempts, deadline, texts
from polybot.retrieval.query import build_query
from polybot.errors import ToolError
from polybot.nodes.base import BaseNode
from polybot.pipeline.context import Context
from polybot.schemas import PendingClarification, ReplyKind, Source
from polybot.tokens import estimate_messages


# ---------------------------------------------------------------- retrieve
class RetrieveDecision(StrEnum):
    OK = "ok"
    ERROR = "error"


class Retrieve(BaseNode):
    """Поисковый запрос — исходный вопрос вместе с уточнениями: по одному ответу
    «да, в заказе» искать нечего."""

    name = "retrieve"
    decisions = RetrieveDecision

    async def run(self, ctx: Context) -> RetrieveDecision:
        query = build_query(ctx.problem_messages)
        top_k = ctx.settings.retrieval.top_k
        try:
            ctx.chunks = await deadline.bounded(
                ctx.services.retriever.search(query, top_k, ctx.exclude_doc_ids), "retrieve")
        except ToolError as exc:
            ctx.fail(f"retrieval_{exc.kind}")
            ctx.note(query=query, error=str(exc), deadline_left_s=deadline.left_for_trace())
            return RetrieveDecision.ERROR
        ctx.note(query=query, top_k=top_k, index_version=getattr(ctx.services.retriever, "version", None),
                 excluded=list(ctx.exclude_doc_ids),
                 chunks=[{"id": c.chunk_id, "score": round(c.score, 4), "rank": c.meta.get("rank"),
                          "source": c.meta.get("source"), "title": c.title, "url": c.url,
                          # что вернул инструмент целиком: по трейсу видно, что попало в промпт,
                          # и ход можно переиграть без поиска (реплей, 9)
                          "text": c.text, "meta": c.meta} for c in ctx.chunks])
        return RetrieveDecision.OK


# ---------------------------------------------------------------- evidence_gate
class EvidenceDecision(StrEnum):
    FOUND = "found"
    NOT_FOUND = "not_found"


class EvidenceGate(BaseNode):
    """Есть ли опора: косинус лучшего чанка ≥ `min_score`. В промпт идут чанки с косинусом
    ≥ `min_chunk_score` (порог ниже: чанк, найденный BM25, может иметь средний косинус, но
    содержать ответ). Пороги подбираются на dev: `python -m harness.retrieval_eval`."""

    name = "evidence_gate"
    decisions = EvidenceDecision

    async def run(self, ctx: Context) -> EvidenceDecision:
        cfg = ctx.settings.retrieval
        best = max((c.score for c in ctx.chunks), default=0.0)
        found = best >= cfg.min_score
        ctx.evidence = [c for c in ctx.chunks if c.score >= cfg.min_chunk_score] if found else []
        ctx.note(best_score=round(best, 4), min_score=cfg.min_score,
                 min_chunk_score=cfg.min_chunk_score, kept=[c.chunk_id for c in ctx.evidence])
        return EvidenceDecision.FOUND if ctx.evidence else EvidenceDecision.NOT_FOUND


# ---------------------------------------------------------------- generate
class LLMReply(BaseModel):
    """Ответ модели — единственный источник схемы (ревью КТ3): из него и JSON Schema для
    `response_format`, и разбор ответа в `validate`. Здесь только форма ответа; бизнес-проверки
    (ссылки на найденные фрагменты, SQL, «заявка создана», эмодзи, длина) — в `Validate`."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["answer", "clarify", "handoff", "out_of_domain", "professional_advice"]
    text: StrictStr
    cited_chunk_ids: list[StrictStr]


def _strip_titles(node: Any) -> Any:
    """Pydantic добавляет `title` к полям и docstring как `description`; провайдеру они не нужны —
    схема в запросе та же, что была написана вручную до 08.12.2026 (tests/test_reply_schema.py)."""
    if isinstance(node, dict):
        return {k: _strip_titles(v) for k, v in node.items() if k not in ("title", "description")}
    if isinstance(node, list):
        return [_strip_titles(v) for v in node]
    return node


REPLY_SCHEMA = _strip_titles(LLMReply.model_json_schema())


@lru_cache(maxsize=8)
def load_prompt(path: Path) -> tuple[str, str]:
    """(текст промпта, версия = имя файла + первые 12 символов sha256)."""
    text = path.read_text(encoding="utf-8")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return text, f"{path.stem}@{sha}"


def prompt_name(path: Path) -> str:
    """Имя промпта в Langfuse: `generate_v0.md` → `generate`; версии — внутри Langfuse."""
    return path.stem.split("_v")[0]


SOURCE_LABELS = {"faq": "FAQ 1cpoly.ru", "manual": "Руководство пользователя",
                 "omnidesk": "Архив ответов службы поддержки", "site": "Сайт 1cpoly.ru"}


def source_label(c) -> str:
    kind = SOURCE_LABELS.get(c.meta.get("source"), "")
    where = c.url or c.meta.get("section", "")
    return " — ".join(x for x in (kind, where) if x) or c.title


def _history_line(t, lim) -> str:
    return f"{'Пользователь' if t.role == 'user' else 'Бот'}: {t.text[:lim.history_chars_per_turn]}"


def _fragment(c) -> str:
    return f"[{c.chunk_id}] {c.title}\nИсточник: {source_label(c)}\n{c.text}"


def _compose(system_prompt: str, history: list[str], fragments: list[str], status: str,
             question: str) -> list[dict[str, str]]:
    hist_text = "\n".join(history) or "(нет)"
    frag_text = "\n\n".join(fragments)
    user = (
        f"Предыдущие сообщения диалога:\n{hist_text}\n\n"
        f"Фрагменты базы знаний:\n{frag_text}\n\n"
        f"{status}\n\n"
        f"Вопрос пользователя:\n" + question
    )
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user}]


def build_messages(ctx: Context, system_prompt: str) -> list[dict[str, str]]:
    """Промпт в пределах бюджета токенов `limits.prompt_max_tokens` (оценка — polybot/tokens.py).

    Не режутся: системные правила, число заданных уточнений и все сообщения пользователя по
    текущей проблеме (вместе ≤ ≈ 5,2 тыс. токенов при лимитах C01 и C04). Остаток бюджета —
    фрагментам по рангу (лучший — всегда, даже сверх бюджета), затем истории от новых реплик
    к старым. Фрагмент, не вошедший в промпт, убирается из `ctx.evidence`: модель его не видела,
    и ссылка на него не должна пройти `validate`. Что отрезано — в выход шага `generate`."""
    lim = ctx.settings.limits
    turns = ctx.session.problem_history[-lim.history_turns:]      # только текущая проблема
    status = (f"Уточняющих вопросов по этой проблеме уже задано: {ctx.session.clarifications} "
              f"из {lim.max_clarifications}.")
    question = "\n".join(ctx.problem_messages)
    budget = lim.prompt_max_tokens

    def size(history: list[str], fragments: list[str]) -> int:
        return estimate_messages(_compose(system_prompt, history, fragments, status, question))

    kept: list = []
    for c in ctx.evidence:
        if not kept or size([], [_fragment(x) for x in [*kept, c]]) <= budget:
            kept.append(c)
    frags = [_fragment(c) for c in kept]
    history: list[str] = []
    for t in reversed(turns):                                       # новые реплики важнее старых
        line = _history_line(t, lim)
        if size([line, *history], frags) > budget:
            break
        history.insert(0, line)

    messages = _compose(system_prompt, history, frags, status, question)
    dropped = [c.chunk_id for c in ctx.evidence if c not in kept]
    ctx.evidence = kept
    ctx.note(prompt_tokens_est=estimate_messages(messages), prompt_budget=budget,
             **({"dropped_fragments": dropped} if dropped else {}),
             **({"dropped_history": len(turns) - len(history)} if len(history) < len(turns) else {}))
    return messages


class GenerateDecision(StrEnum):
    OK = "ok"
    ERROR = "error"
    DISABLED = "disabled"          # выключатель LLM__ENABLED=false (7.4): сразу к консультанту


def _charge_failed_attempts(ctx: Context, messages: list[dict[str, str]]) -> float:
    """Время, токены и стоимость упавших попыток LLM — в расход хода: иначе при повторах
    `llm_latency_ms` и стоимость занижены ровно тогда, когда что-то идёт не так. Попытка без
    данных о токенах (тайм-аут, 5xx) не считается бесплатной: она идёт в `cost_unknown_calls`,
    а в `cost_rub_max` — по оценке сверху (промпт по polybot/tokens.py + `max_tokens` ответа).
    Возвращает известную стоимость упавших попыток, ₽."""
    cfg, u = ctx.settings.llm, ctx.llm_usage
    cost = upper = 0.0
    for a in attempts.current():
        if a["tool"] != "llm" or a["ok"]:
            continue
        u.latency_ms += a["latency_ms"]
        if not a.get("tokens_known", True):
            u.cost_unknown_calls += 1
            upper += (estimate_messages(messages) * cfg.price_in_per_1k + cfg.max_tokens * cfg.price_out_per_1k) / 1000
            continue
        u.prompt_tokens += a["prompt_tokens"]
        u.completion_tokens += a["completion_tokens"]
        cost += (a["prompt_tokens"] * cfg.price_in_per_1k + a["completion_tokens"] * cfg.price_out_per_1k) / 1000
    u.cost_rub = round(u.cost_rub + cost, 6)
    u.cost_rub_max = round(u.cost_rub_max + cost + upper, 6)
    return round(cost, 6)


class Generate(BaseNode):
    name = "generate"
    decisions = GenerateDecision

    async def run(self, ctx: Context) -> GenerateDecision:
        if not ctx.settings.llm.enabled:
            ctx.reason = "generation_disabled"
            ctx.note(enabled=False)
            return GenerateDecision.DISABLED
        system_prompt, version = load_prompt(ctx.settings.prompt_file)
        ctx.prompt_version = version
        messages = build_messages(ctx, system_prompt)
        cfg = ctx.settings.llm
        # В Langfuse — generation: промпт целиком (уже замаскирован), ответ модели, токены,
        # стоимость. В StepRecord промпт не пишем — он восстанавливается из шагов и версии промпта.
        with ctx.services.tracer.generation(
            "llm", input=messages, model=getattr(ctx.services.llm, "model_name", cfg.model_uri),
            model_parameters={"temperature": cfg.temperature, "max_tokens": cfg.max_tokens,
                              "reasoning_effort": cfg.reasoning_effort,
                              "response_format": cfg.response_format},
            metadata={"prompt_version": version, "n_fragments": len(ctx.evidence),
                      "deadline_left_s": deadline.left_for_trace()},
            prompt=ctx.services.tracer.prompt(prompt_name(ctx.settings.prompt_file), system_prompt, version),
        ) as gen:
            try:
                result = await deadline.bounded(
                    ctx.services.llm.complete(messages, json_schema=REPLY_SCHEMA), "llm")
            except ToolError as exc:
                ctx.fail(f"llm_{exc.kind}")
                spent = _charge_failed_attempts(ctx, messages)
                ctx.note(prompt_version=version, error=str(exc), deadline_left_s=deadline.left_for_trace(),
                         failed_attempts_cost_rub=spent)
                gen.update(level="ERROR", status_message=f"llm_{exc.kind}: {exc}",
                           cost_details={"total": spent})
                return GenerateDecision.ERROR
            failed_cost = _charge_failed_attempts(ctx, messages)
            cost = (result.prompt_tokens * cfg.price_in_per_1k
                    + result.completion_tokens * cfg.price_out_per_1k) / 1000
            gen.update(output=result.text, model=result.model,
                       usage_details={"input": result.prompt_tokens, "output": result.completion_tokens},
                       cost_details={"total": round(cost + failed_cost, 6)},
                       metadata={"prompt_version": version, "latency_ms": result.latency_ms,
                                 "cost_currency": "RUB"})
        ctx.llm_raw = result.text
        u = ctx.llm_usage
        u.model, u.calls = result.model, u.calls + 1
        u.prompt_tokens += result.prompt_tokens
        u.completion_tokens += result.completion_tokens
        u.latency_ms += result.latency_ms
        u.cost_rub = round(u.cost_rub + cost, 6)
        u.cost_rub_max = round(u.cost_rub_max + cost, 6)
        ctx.note(prompt_version=version, model=result.model, prompt_tokens=result.prompt_tokens,
                 completion_tokens=result.completion_tokens, latency_ms=result.latency_ms,
                 cost_rub=round(cost, 6),
                 raw=result.text)
        return GenerateDecision.OK


# ---------------------------------------------------------------- validate
# C07: никаких прямых правок БД и SQL.
SQL_RE = re.compile(
    r"\b(select|update|delete|insert|alter|drop|truncate)\b[^.\n]{0,60}\b(from|set|into|table|where)\b"
    r"|sql[- ]?запрос|через\s+sql|консол[ьи]\s+(субд|sql)",
    re.I,
)
# C06: не заявляем о созданной заявке без подтверждённой интеграции.
FALSE_HANDOFF_RE = re.compile(
    r"(заявк\w*|обращени\w*)\s+(уже\s+)?(создан\w*|оформлен\w*|передан\w*|зарегистрирован\w*)", re.I
)
# C10: без эмодзи.
EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF]")
MAX_REPLY_CHARS = 3500   # запас до лимита сообщения Telegram (4096)

REFUSAL_TEMPLATES = {
    "out_of_domain": texts.REFUSE,
    "professional_advice": texts.REFUSE_PROFESSIONAL,
}


FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S | re.I)


def strip_fences(raw: str) -> str:
    """Без json_schema (response_format=json_object/none) модели иногда оборачивают JSON
    в ```json … ```. Снимаем обёртку; остальной текст не трогаем."""
    m = FENCE_RE.match(raw)
    return m.group(1) if m else raw


class ValidateDecision(StrEnum):
    OK = "ok"
    FAIL = "fail"


class Validate(BaseNode):
    """Проверка ответа LLM кодом. Не прошёл — готовый fallback без повторной генерации (2.2)."""

    name = "validate"
    decisions = ValidateDecision

    async def run(self, ctx: Context) -> ValidateDecision:
        problem = self._problem(ctx)
        if problem is not None:
            ctx.fail(f"validation_{problem}")
            ctx.note(failed=problem)
            return ValidateDecision.FAIL
        return ValidateDecision.OK

    def _problem(self, ctx: Context) -> str | None:
        try:
            draft = LLMReply.model_validate_json(strip_fences(ctx.llm_raw or ""))
        except ValidationError as exc:
            # json_invalid — не JSON вовсе; остальное — JSON не по схеме
            return "bad_json" if any(e["type"] == "json_invalid" for e in exc.errors()) else "bad_schema"
        kind = draft.type

        # Второй рубеж проверки домена (C05): классификатор пропустил запрос, LLM его отклонила.
        # Текст отказа — готовый шаблон: текст модели не показываем, чтобы посторонняя задача
        # не была выполнена даже частично.
        if kind in REFUSAL_TEMPLATES:
            ctx.reply(ReplyKind.REFUSE, REFUSAL_TEMPLATES[kind], reason=f"llm_{kind}")
            ctx.note(type=kind, reply_kind=ctx.reply_kind,
                     classifier_label=(ctx.domain or {}).get("label"))
            return None

        text, cited = draft.text.strip(), list(draft.cited_chunk_ids)
        if not text:                                   # бизнес-правило: пустой текст не показываем
            return "bad_schema"
        if len(text) > MAX_REPLY_CHARS:
            return "too_long"
        if SQL_RE.search(text):
            return "unsafe_db_advice"
        if FALSE_HANDOFF_RE.search(text):
            return "false_handoff_claim"
        if EMOJI_RE.search(text):
            return "tone_emoji"

        if kind == "answer":
            known = {c.chunk_id: c for c in ctx.evidence}
            if not cited:
                return "uncited_answer"
            # The prompt displays identifiers in [brackets]. Accept that exact wrapper,
            # but never infer an identifier or admit a source outside this turn's evidence.
            normalized = []
            for cid in cited:
                clean = cid.strip()
                if clean not in known and clean.startswith("[") and clean.endswith("]"):
                    clean = clean[1:-1].strip()
                if clean not in known:
                    return "unknown_citation"
                normalized.append(clean)
            if normalized != cited:
                ctx.note(citations_normalized=True, cited_original=cited)
            cited = normalized
            if any(cid not in known for cid in cited):
                return "unknown_citation"
            seen: dict[str, Source] = {}
            for cid in cited:
                c = known[cid]
                doc_id = c.meta.get("doc_id") or c.chunk_id.split("#", 1)[0]
                seen.setdefault(doc_id, Source(title=c.title, url=c.url, doc_id=doc_id))
            ctx.sources = list(seen.values())
            ctx.reply(ReplyKind.ANSWER, text, reason="grounded_answer")
        elif kind == "clarify":
            asked = [t.text for t in ctx.session.problem_history if t.role == "assistant" and t.kind is ReplyKind.CLARIFY]
            if ctx.clarifications_left <= 0:
                # Шестого уточнения нет: предлагаем консультанта (C04).
                ctx.reply(ReplyKind.HANDOFF, f"{texts.HANDOFF_LIMIT} {texts.HANDOFF_TAIL}",
                          reason="clarify_limit")
            elif asked and text == asked[-1]:
                # Тот же вопрос дословно: пользователь уже ответил на него (часто «не знаю»), повтор не
                # даст новых сведений — только ходы до лимита (диалоги 09.12.2026). Консультант.
                ctx.reply(ReplyKind.HANDOFF, f"{texts.HANDOFF_LIMIT} {texts.HANDOFF_TAIL}",
                          reason="clarify_repeated")
            else:
                ctx.reply(ReplyKind.CLARIFY, text, reason="question_unclear")
                ctx.set_pending = PendingClarification.QUESTION
        else:
            ctx.reply(ReplyKind.HANDOFF, f"{text} {texts.HANDOFF_TAIL}", reason="client_specific")
        ctx.note(type=kind, cited=cited, reply_kind=ctx.reply_kind)
        return None
