"""Конфигурация бота. Значения берутся из переменных окружения и `bot/.env`.

Вложенные поля задаются через двойное подчёркивание: `LLM__BASE_URL` → `settings.llm.base_url`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BOT_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = BOT_DIR.parent


class LLMSettings(BaseModel):
    """OpenAI-совместимый сервер.

    - Yandex AI Studio: base_url `https://ai.api.cloud.yandex.net/v1`, `project` = id каталога,
      `model` = имя модели (`qwen3.6-35b-a3b`) — клиент сам соберёт URI `gpt://<каталог>/<модель>`;
    - Ollama: `http://host:11434/v1`; vLLM: `http://host:8000/v1`; `project` не нужен.
    """

    # Выключатель генерации (design doc 7.4): false — LLM не вызывается, на доменные вопросы с
    # опорой бот честно говорит, что проверенного ответа сейчас нет, и предлагает консультанта.
    # Отказы, уточнения и передача работают. Меняется в .env и перезапуском бота.
    enabled: bool = True
    base_url: str = "https://ai.api.cloud.yandex.net/v1"
    model: str = "qwen3.6-35b-a3b"
    api_key: SecretStr = SecretStr("not-needed")
    project: str | None = None             # Yandex: id каталога (заголовок OpenAI-Project)
    # Попытка — min(timeout_s, остаток дедлайна хода); повтор — только если до дедлайна
    # остаётся ≥ min_retry_s (polybot/deadline.py). Повторы делает наш клиент, не SDK.
    timeout_s: float = 12.0
    max_retries: int = 1
    min_retry_s: float = 5.0
    temperature: float = 0.1
    # seed поддерживается не всеми провайдерами (в документации Yandex не упомянут): None — не передаём
    seed: int | None = None
    max_tokens: int = 700
    # Режим рассуждений (Qwen3.x и др.). С ним рассуждение съедает max_tokens и ответ приходит пустым
    # (finish_reason=length), задержка растёт в разы. "none" — выключить; пусто — не передавать.
    reasoning_effort: str | None = "none"
    # json_schema → json_object → none: что поддерживает провайдер, проверяет polybot.check_llm
    response_format: Literal["json_schema", "json_object", "none"] = "json_schema"
    # Yandex: x-data-logging-enabled: false — запросы не используются для улучшения сервиса (C08)
    disable_data_logging: bool = True
    # Цена за 1000 токенов, ₽ (для стоимости прогона). Qwen3.6 35B в Yandex AI Studio: 0,2 / 0,3.
    price_in_per_1k: float = 0.2
    price_out_per_1k: float = 0.3

    @property
    def model_uri(self) -> str:
        if self.project and not self.model.startswith("gpt://"):
            return f"gpt://{self.project}/{self.model}"
        return self.model


class RetrievalSettings(BaseModel):
    # Qdrant: сервер (docker compose) или локальная папка (без Docker). Если задан qdrant_path,
    # используется он.
    qdrant_url: str | None = "http://localhost:6333"
    qdrant_path: Path | None = BOT_DIR / "data" / "qdrant_local"
    collection: str = "polygraphy_kb"
    dense_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    models_dir: Path = BOT_DIR / "models"           # кэш весов fastembed (в .gitignore)
    # Сколько токенов фрагмента видит dense-модель. 128 — лимит из tokenizer_config MiniLM (на такой
    # длине её обучали); позиций у модели 512. Больше — эксперимент: индекс пересобирается.
    dense_max_tokens: int = 128
    timeout_s: float = 3.0
    max_retries: int = 1
    top_k: int = 5
    prefetch_k: int = 30                            # кандидатов от каждого из dense и BM25 до RRF
    mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    bm25_weight: float = 2.0                        # вес BM25 в RRF (dense = 1); выбран на dev 18.11
    # вес BM25 по заголовкам разделов (индекс schema 2); 0 — сигнал выключен
    title_weight: float = 1.0
    # Сколько чанков архива OmniDesk допускается в top_k (остальное — FAQ и руководство).
    # omnidesk_k ≥ top_k — без квоты, одна общая выдача.
    omnidesk_k: int = 2
    # evidence_gate: опора есть, если косинус лучшего чанка ≥ min_score; в промпт идут чанки
    # с косинусом ≥ min_chunk_score. Подбираются на dev (harness.retrieval_eval).
    min_score: float = 0.5
    min_chunk_score: float = 0.3
    # Индексация
    chunk_chars: int = 900
    chunk_overlap: int = 150
    # Закладка в пути фрагмента руководства («… → Закладка «Макеты»») для разделов, где закладки
    # описаны абзацами, а не заголовками (глава 2). Опыт 18.12.2026; меняет версию индекса.
    manual_tab_titles: bool = False

    @field_validator("qdrant_path", "models_dir", mode="before")
    @classmethod
    def _relative_to_bot(cls, v):
        """Пустая строка в .env — «не задано»; относительный путь — от папки bot/."""
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        p = Path(v)
        return p if p.is_absolute() else BOT_DIR / p


class LimitSettings(BaseModel):
    max_input_chars: int = 2000          # C01
    max_clarifications: int = 5          # C04, 2.3: на одну проблему
    # Незакрытая проблема (цепочка уточнений, ожидание ответа, предложение консультанта), по которой
    # пользователь молчит дольше этого срока, сбрасывается перед следующим сообщением: вопрос через
    # несколько дней — новый, а не продолжение старого уточнения. 0 — не сбрасывать.
    problem_ttl_s: float = 86400.0
    max_steps: int = 10                  # бюджет шагов графа (самый длинный путь — 7 узлов)
    # C09: жёсткий потолок хода (очередь чата, поиск, LLM). Намеренно выше цели P95 ≤ 15 с: при
    # дедлайне, равном SLO, медленный хвост превращался бы в fallback, а P95 выполнялся бы по
    # построению; и повтор LLM после таймаута попытки (12 с) не помещался бы никогда.
    turn_deadline_s: float = 25.0
    history_turns: int = 4               # сколько последних реплик идёт в промпт
    history_chars_per_turn: int = 500
    # Бюджет всего промпта генерации, токенов (оценка — polybot/tokens.py). Сейчас промпт ≈ 2,3 тыс.;
    # бюджет срабатывает в крайних случаях: длинная цепочка уточнений + 5 длинных фрагментов.
    prompt_max_tokens: int = 6000


class TelegramSettings(BaseModel):
    token: SecretStr = SecretStr("")      # от @BotFather; только в .env
    # Кто может писать боту, пока он в разработке: id пользователей Telegram через запятую.
    # Пусто — все. Узнать свой id: написать боту /id.
    allowed_user_ids: str = ""

    @property
    def allowed(self) -> set[int]:
        return {int(x) for x in self.allowed_user_ids.replace(" ", "").split(",") if x}


class StorageSettings(BaseModel):
    # memory — в памяти (тесты, харнесс); sqlite — переживает перезапуск (Telegram)
    backend: Literal["memory", "sqlite"] = "sqlite"
    sqlite_path: Path = BOT_DIR / "data" / "polybot.sqlite3"
    keep_history: int = 50               # сколько реплик чата хранить
    # Автоочистка SQLite (C08): записи старше retention_days удаляет сам бот — при запуске и затем
    # раз в retention_interval_s. 0 — не чистить (тогда `python -m polybot.retention … --apply` вручную).
    retention_days: float = 90
    retention_interval_s: float = 86400

    @field_validator("sqlite_path", mode="after")
    @classmethod
    def _abs(cls, v: Path) -> Path:
        return v if v.is_absolute() else BOT_DIR / v


class HandoffSettings(BaseModel):
    # Где хранится черновик, решает STORAGE__BACKEND: sqlite — таблица handoff_requests в той же
    # базе, что сессии (Telegram); харнесс и тесты держат черновики в памяти.
    timeout_s: float = 3.0


class TracingSettings(BaseModel):
    """Langfuse (design doc 9, ADR-005). Без ключей трейсинг выключен (NullTracer).
    Локальный Langfuse: `docker compose --profile observability up -d` в папке bot/;
    ключи проекта задаются там же (LANGFUSE_INIT_PROJECT_*), сюда — те же значения."""

    enabled: bool = True
    host: str = "http://localhost:3000"
    public_key: str = ""
    secret_key: SecretStr = SecretStr("")
    # dev — бот на ноутбуке, pilot — бот у консультантов, harness — прогоны (ставит харнесс сам):
    # в интерфейсе и дашборде фильтруются раздельно. С pilot бот не стартует на dev-ключах.
    environment: str = "dev"
    # версия кода в трейсе; пусто — git SHA (+ -dirty при незакоммиченных правках)
    release: str = ""
    sample_rate: float = 1.0
    timeout_s: int = 5


class AlertSettings(BaseModel):
    """Сторож `python -m polybot.watchdog` (design doc 9.6, 12.2): куда и при каких порогах слать
    алерты. Пустой chat_id — алерты печатаются в stdout (cron пришлёт почтой)."""

    chat_id: str = ""                    # служебный чат команды; бот должен быть в нём участником
    heartbeat_interval_s: float = 60     # как часто бот пишет data/heartbeat.json
    heartbeat_stale_s: float = 180       # старше — бот упал или завис
    window_min: int = 60                 # окно для SLI по логу
    min_turns: int = 5                   # меньше ходов — доли не считаем
    fallback_share: float = 0.2
    slow_share: float = 0.1              # ходов дольше 15 с (цель M13 — не больше 5%)
    repeat_min: int = 60                 # как часто напоминать об активном алерте


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BOT_DIR / ".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    llm: LLMSettings = Field(default_factory=LLMSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    limits: LimitSettings = Field(default_factory=LimitSettings)
    telegram: TelegramSettings = Field(default_factory=TelegramSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    handoff: HandoffSettings = Field(default_factory=HandoffSettings)
    tracing: TracingSettings = Field(default_factory=TracingSettings)
    alerts: AlertSettings = Field(default_factory=AlertSettings)
    prompt_file: Path = BOT_DIR / "prompts" / "generate_v1.md"   # v0 — без правила 5 о домене (до 10.12.2026)
    domain_classifier_dir: Path = REPO_DIR / "domain_classifier"
