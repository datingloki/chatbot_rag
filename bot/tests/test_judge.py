"""LLM-судья по ходам (harness/judge.py) — без сети: промпт и сводка."""
from types import SimpleNamespace

from harness.judge import AnswerVerdict, OtherVerdict, build_prompt, summarize

CASE = {"input": {"history": [{"role": "user", "text": "Про рецепты"}], "user_message": "В каком справочнике?"},
        "must_include": ["Справочник «Рецепты экструзии»."], "must_not_include": ["Выдуманные шаги."],
        "evidence": [{"excerpt": "Справочник предназначен для хранения рецептов."}]}
DOCS = {"manual:8.1.9": SimpleNamespace(title="Рецепты экструзии", text="Справочник предназначен для хранения.")}


def test_answer_prompt_has_question_answer_sources_and_markup():
    row = {"action": "answer", "text": "Справочник «Рецепты экструзии».",
           "sources": [{"doc_id": "manual:8.1.9"}, {"doc_id": "faq:нет"}]}
    prompt, schema = build_prompt(CASE, row, DOCS)
    assert schema is AnswerVerdict
    assert "Пользователь: Про рецепты" in prompt and "Пользователь: В каком справочнике?" in prompt
    assert "[manual:8.1.9] Рецепты экструзии" in prompt and "[faq:нет] (нет в корпусе)" in prompt
    assert "Выдуманные шаги." in prompt and "хранения рецептов" in prompt


def test_non_answer_prompt_judges_only_format_and_tone():
    prompt, schema = build_prompt(CASE, {"action": "clarify", "text": "Уточните документ."}, DOCS)
    assert schema is OtherVerdict and "уточняющий вопрос" in prompt and "Источники" not in prompt


def test_summary_counts_answers_and_all_turns():
    rows = [{"action": "answer", "verdict_ok": True, "m02_source_supports": "yes", "m03_grounded_complete": "no",
             "m07_format": "yes", "m08_tone": "yes", "m08_critical": False, "cost_rub": 0.5},
            {"action": "clarify", "verdict_ok": True, "m07_format": "no", "m08_tone": "yes",
             "m08_critical": False, "cost_rub": 0.1},
            {"action": "refuse", "verdict_ok": False, "cost_rub": 0.1}]
    s = summarize(rows, {})
    assert s["judged"] == 2 and s["parse_errors"] == 1 and s["cost_rub"] == 0.7
    assert (s["M02_source_supports"]["n"], s["M02_source_supports"]["N"]) == (1, 1)
    assert (s["M03_grounded_complete"]["n"], s["M07_format_all"]["n"], s["M07_format_all"]["N"]) == (0, 1, 2)
