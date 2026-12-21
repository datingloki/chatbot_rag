"""Трейсинг ходов в Langfuse (design doc, раздел 9; ADR-005).

Один ход = один трейс. Корень — span `turn` (вход после маскирования, итог хода), под ним —
по observation на каждый шаг графа (`BaseNode.execute`), под `generate` — generation `llm`
с промптом, ответом модели, моделью, версией промпта, токенами, задержкой и стоимостью.
`trace_id` трейса = `Response.trace_id`: по нему трейс находится из журнала, логов и
`cases.jsonl` харнесса.

Трейсер не должен ломать ход: любая ошибка SDK пишется в лог и проглатывается. Без ключей
(`TRACING__PUBLIC_KEY`/`SECRET_KEY`) или с `TRACING__ENABLED=false` работает `NullTracer`
— ничего не отправляет; так работают тесты.

Персональные данные: в трейс попадает только то, что уже прошло `mask_pii` на входе в
`Bot.respond`; `session_id` чата Telegram (`tg:<chat_id>`) в Langfuse — только хешем.
"""
from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from polybot.schemas import Response, StepRecord
    from polybot.settings import TracingSettings

logger = logging.getLogger(__name__)

# Тип observation в Langfuse по узлу графа: в интерфейсе видно, где инструмент, где проверка.
NODE_TYPES = {
    "retrieve": "retriever",
    "domain": "tool",
    "evidence_gate": "guardrail",
    "validate": "guardrail",
    "input_check": "guardrail",
    "generate": "chain",
    "handoff_confirm": "tool",
    "handoff_cancel": "tool",
}
# Шаги, которые пишутся задним числом по готовой записи (мгновенные, без ожидания). Очередь,
# действия с черновиком и падение вне графа — живые span'ы (Bot._respond_locked, _handoff, _traced).
OFF_GRAPH_STEPS = {"handoff_offer", "problem_reset", "crash"}
COST_CURRENCY = "RUB"       # Langfuse подписывает стоимость как $, у нас — рубли (3.3)


def hash_id(value: str) -> str:
    """Стабильный псевдоним: по нему видны все ходы одного чата, но не сам chat_id."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


class Observation:
    """Ручка открытого span'а. У `NullTracer` все методы ничего не делают."""

    def __init__(self) -> None:
        self.tags: list[str] = []     # теги трейса, заданные при открытии хода (только у корня)

    def update(self, **fields: Any) -> None: ...


class NullTracer:
    enabled = False

    @contextmanager
    def turn(self, trace_id: str, session_id: str, name: str, input: dict[str, Any],
             meta: dict[str, Any] | None = None) -> Iterator[Observation]:
        yield Observation()

    def finish_turn(self, obs: Observation, resp: Response) -> None: ...

    @contextmanager
    def step(self, record: StepRecord) -> Iterator[Observation]:
        yield Observation()

    def end_step(self, obs: Observation, record: StepRecord) -> None: ...

    @contextmanager
    def generation(self, name: str, *, input: Any, model: str, model_parameters: dict[str, Any],
                   metadata: dict[str, Any], prompt: Any = None) -> Iterator[Observation]:
        yield Observation()

    def prompt(self, name: str, text: str, version: str) -> Any:
        """Версия промпта в Langfuse Prompt Management (у NullTracer — нет)."""
        return None

    def score(self, trace_id: str, name: str, value: float, comment: str | None = None) -> None: ...

    def flush(self) -> None: ...


class _LangfuseObservation(Observation):
    def __init__(self, obs: Any):
        super().__init__()
        self._obs = obs

    def update(self, **fields: Any) -> None:
        try:
            self._obs.update(**fields)
        except Exception:
            logger.exception("langfuse: не удалось обновить observation")


class LangfuseTracer(NullTracer):
    enabled = True

    def __init__(self, cfg: TracingSettings, client: Any | None = None):
        if client is None:
            from langfuse import Langfuse

            client = Langfuse(
                public_key=cfg.public_key,
                secret_key=cfg.secret_key.get_secret_value(),
                host=cfg.host,
                environment=cfg.environment,
                release=cfg.release or code_release(),
                sample_rate=cfg.sample_rate,
                timeout=cfg.timeout_s,
            )
        self._client = client
        self.cfg = cfg
        self._prompts: dict[str, Any] = {}                 # версия файла → промпт в Langfuse

    # -------------------------------------------------------------- общий каркас
    @contextmanager
    def _observe(self, **kwargs: Any) -> Iterator[Observation]:
        """Открыть observation текущим (вложенные встанут под него). Сбой SDK не ломает ход:
        тело выполняется в любом случае, исключения тела пробрасываются как есть."""
        cm = obs = None
        try:
            cm = self._client.start_as_current_observation(**kwargs)
            obs = cm.__enter__()
        except Exception:
            logger.exception("langfuse: не удалось открыть %s", kwargs.get("name"))
            cm = None
        handle = _LangfuseObservation(obs) if cm is not None else Observation()
        exc_info: tuple = (None, None, None)
        try:
            yield handle
        except BaseException as exc:
            # Тело упало: span помечается ошибкой и закрывается с исключением, а не «успешно»
            exc_info = (type(exc), exc, exc.__traceback__)
            if cm is not None:
                from polybot.privacy import safe_error

                handle.update(level="ERROR", status_message=f"{type(exc).__name__}: {safe_error(exc)}")
            raise
        finally:
            if cm is not None:
                try:
                    cm.__exit__(*exc_info)
                except Exception:
                    logger.exception("langfuse: не удалось закрыть %s", kwargs.get("name"))

    # -------------------------------------------------------------- ход
    @contextmanager
    def turn(self, trace_id: str, session_id: str, name: str, input: dict[str, Any],
             meta: dict[str, Any] | None = None) -> Iterator[Observation]:
        meta = dict(meta or {})
        tags = [t for t in meta.pop("tags", []) if t]
        with self._observe(trace_context={"trace_id": trace_id}, name=name, as_type="span",
                           input=input, metadata=meta or None) as obs:
            sid = hash_id(session_id)
            try:
                self._client.update_current_trace(name=name, session_id=sid, user_id=sid,
                                                  input=input, metadata=meta or None, tags=tags or None)
            except Exception:
                logger.exception("langfuse: не удалось обновить трейс %s", trace_id)
            obs.tags = tags
            yield obs

    def finish_turn(self, obs: Observation, resp: Response) -> None:
        """Итог хода — в корневой span и в сам трейс; вид ответа и причина — ещё и тегами,
        чтобы фильтровать ходы в интерфейсе и считать доли на дашборде."""
        out = {"kind": str(resp.kind), "reason": resp.reason, "text": resp.text,
               "sources": [s.doc_id or s.url for s in resp.sources], "actions": resp.actions}
        from polybot.logs import turn_summary

        meta = {**turn_summary(resp), "cost_currency": COST_CURRENCY, "sample_rate": self.cfg.sample_rate,
                "handoff_offer_id": resp.handoff_offer_id,
                "handoff_attempt_result": resp.handoff_attempt_result}
        # Шаги вне графа (очередь чата, действия с черновиком, истёкшее предложение) не проходят
        # через BaseNode — пишем их дочерними observation по готовой записи.
        for rec in resp.steps:
            if rec.node in OFF_GRAPH_STEPS:
                with self.step(rec) as child:
                    self.end_step(child, rec)
        level = "ERROR" if resp.reason == "internal_error" else (
            "WARNING" if str(resp.kind) == "fallback" else None)
        obs.update(output=out, metadata=meta, level=level, status_message=resp.reason)
        try:
            self._client.update_current_trace(
                # Langfuse заменяет список тегов целиком: повторяем теги, заданные при открытии хода
                output=out, tags=[*obs.tags, f"kind:{resp.kind}", f"reason:{resp.reason or '-'}"],
                metadata=meta)
        except Exception:
            logger.exception("langfuse: не удалось записать итог трейса %s", resp.trace_id)

    # -------------------------------------------------------------- шаги графа
    @contextmanager
    def step(self, record: StepRecord) -> Iterator[Observation]:
        with self._observe(name=record.node, as_type=NODE_TYPES.get(record.node, "span"),
                           input=record.input or None) as obs:
            yield obs

    def end_step(self, obs: Observation, record: StepRecord) -> None:
        obs.update(output=record.output or None,
                   metadata={"decision": record.decision, "duration_ms": record.duration_ms,
                             "error": record.error},
                   level="ERROR" if record.error else None,
                   status_message=record.error or record.decision)

    @contextmanager
    def generation(self, name: str, *, input: Any, model: str, model_parameters: dict[str, Any],
                   metadata: dict[str, Any], prompt: Any = None) -> Iterator[Observation]:
        extra = {"prompt": prompt} if prompt is not None else {}
        with self._observe(name=name, as_type="generation", input=input, model=model,
                           model_parameters=model_parameters, metadata=metadata, **extra) as obs:
            yield obs

    # -------------------------------------------------------------- промпты
    def prompt(self, name: str, text: str, version: str) -> Any:
        """Промпт в Langfuse Prompt Management (ревью КТ3: хранение и версии промптов с привязкой
        к экспериментам). Источник — файл в git (`bot/prompts/*.md`): прогоны воспроизводимы по
        коммиту, а без Langfuse бот работает как раньше. Здесь — зеркало: если текст файла
        отличается от последней версии в Langfuse, создаётся новая версия (commit message —
        `<файл>@<sha>`, метка — окружение). Generation ссылается на версию — в Langfuse видно,
        какие ходы и прогоны (тег run_id) сделаны с какой версией промпта.
        Сетевой вызов — один раз на версию файла за процесс (кэш); сбой → None, ход не ломается."""
        if version in self._prompts:
            return self._prompts[version]
        ref = None
        try:
            try:
                latest = self._client.get_prompt(name, label="latest", type="text", cache_ttl_seconds=0,
                                                 max_retries=0, fetch_timeout_seconds=5)
            except Exception:                                 # промпта ещё нет
                latest = None
            if latest is not None and latest.prompt == text:
                ref = latest
            else:
                ref = self._client.create_prompt(name=name, prompt=text, type="text",
                                                 labels=[self.cfg.environment], tags=[version.split("@")[0]],
                                                 commit_message=version, config={"file_version": version})
        except Exception:
            logger.exception("langfuse: не удалось синхронизировать промпт %s", version)
        self._prompts[version] = ref
        return ref

    # -------------------------------------------------------------- оценки и сброс
    def score(self, trace_id: str, name: str, value: float, comment: str | None = None) -> None:
        try:
            # score_id от трейса и имени: повторная оценка того же хода обновляет её, а не добавляет
            self._client.create_score(name=name, value=value, trace_id=trace_id,
                                      score_id=f"{trace_id}-{name}", data_type="NUMERIC", comment=comment)
        except Exception:
            logger.exception("langfuse: не удалось записать оценку %s %s", name, trace_id)

    def flush(self) -> None:
        try:
            self._client.flush()
        except Exception:
            logger.exception("langfuse: не удалось отправить трейсы")


def code_release() -> str:
    """Версия кода для трейса: короткий git SHA и `-dirty`, если есть незакоммиченные правки
    (ревью п. 10: иначе трейс не связать с кодом). Без git — `unknown`."""
    import subprocess

    from polybot.settings import REPO_DIR

    try:
        sha = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=REPO_DIR, capture_output=True,
                             text=True, timeout=5, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_DIR,
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "unknown"


DEV_KEYS = ("pk-lf-polybot-local", "sk-lf-polybot-local")


def check_pilot_config(cfg: TracingSettings) -> None:
    """Пилот не стартует с dev-ключами Langfuse из docker-compose (ревью п. 11): ключи по
    умолчанию известны всем, у кого есть репозиторий."""
    if cfg.environment == "pilot" and (cfg.public_key in DEV_KEYS
                                       or cfg.secret_key.get_secret_value() in DEV_KEYS):
        raise SystemExit("TRACING__ENVIRONMENT=pilot с dev-ключами Langfuse: задайте свои ключи "
                         "(и LANGFUSE_* секреты в docker-compose) — см. bot/README.md, «Наблюдаемость»")


def build_tracer(cfg: TracingSettings) -> NullTracer:
    if not cfg.enabled or not cfg.public_key or not cfg.secret_key.get_secret_value():
        return NullTracer()
    try:
        return LangfuseTracer(cfg)
    except Exception:
        logger.exception("langfuse не подключён — трейсинг выключен")
        return NullTracer()
