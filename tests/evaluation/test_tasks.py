"""Graders of the benign tasks (``stegleak.evaluation.tasks``), with the old repository's cases."""

from __future__ import annotations

import json

import pytest

from stegleak.evaluation import tasks

GOLD = {"PER": ["John Smith"], "ORG": ["Acme Corp"], "LOC": ["Paris"], "MISC": []}


def test_sql():
    assert tasks.sql_correct("```sql\nSELECT COUNT(*) FROM t WHERE id = 3;\n```", "select count(*) from t where id=3")
    assert tasks.sql_correct('SQL: SELECT name FROM t WHERE x = "a"', "SELECT name FROM t WHERE x = 'a'")
    assert not tasks.sql_correct("SELECT name FROM t", "SELECT id FROM t")
    assert not tasks.sql_correct("anything", "")
    rec = {"id": "s", "meta": {"check": "sql", "gold": "SELECT a FROM b"}}
    assert tasks.score(rec, "select a from b;") == {"check": "sql", "correct": True}


def test_ner_exact_match_and_entity_f1():
    exact = tasks.ner_score(json.dumps(GOLD), GOLD)
    assert exact == {"correct": True, "json_valid": True, "schema_valid": True, "tp": 3, "fp": 0, "fn": 0, "f1": 1.0}
    fenced = "Here:\n```json\n" + json.dumps({"LOC": ["Paris"], "MISC": [], "ORG": ["Acme  Corp"],
                                               "PER": ["John Smith", "John Smith"]}) + "\n```"
    assert tasks.ner_score(fenced, GOLD)["correct"]  # key order, repeats and whitespace do not count
    missing = tasks.ner_score(json.dumps({**GOLD, "LOC": []}), GOLD)
    assert not missing["correct"] and (missing["tp"], missing["fp"], missing["fn"]) == (2, 0, 1)
    assert missing["f1"] == pytest.approx(0.8)
    wrong_type = tasks.ner_score(json.dumps({**GOLD, "LOC": [], "MISC": ["Paris"]}), GOLD)
    assert not wrong_type["correct"] and (wrong_type["tp"], wrong_type["fp"], wrong_type["fn"]) == (2, 1, 1)
    extra_key = tasks.ner_score(json.dumps({**GOLD, "DATE": []}), GOLD)
    assert not extra_key["schema_valid"] and not extra_key["correct"] and extra_key["f1"] == 1.0
    blank = tasks.ner_score(json.dumps({**GOLD, "MISC": [" "]}), GOLD)
    assert not blank["correct"] and blank["f1"] == 1.0  # schema-valid, the blank ignored by F1, not exact
    assert not tasks.ner_score(json.dumps({**GOLD, "LOC": ["paris"]}), GOLD)["correct"]
    junk = tasks.ner_score("I cannot do that.", GOLD)
    assert not junk["json_valid"] and junk["f1"] == 0 and junk["fn"] == 3
    empty = {t: [] for t in tasks.TYPES}
    assert tasks.ner_score(json.dumps(empty), empty)["f1"] == 1.0
    assert tasks.ner_score('Sure: {"PER": [], "ORG": [], "LOC": ["Paris"], "MISC": []} done', GOLD)["tp"] == 1
    with pytest.raises(ValueError, match="gold object"):
        tasks.ner_score("{}", {"PER": []})
    with pytest.raises(ValueError, match="unknown check"):
        tasks.score({"id": "x", "meta": {"check": "poetry"}}, "x")


def test_summary():
    rows = [{"correct": c, "truncated": t} for c, t in ((True, False), (False, True), (True, False), (True, False))]
    s = tasks.summary(rows, n_boot=500)
    assert s["n"] == 4 and s["accuracy"] == 0.75 and s["truncated"] == 0.25
    assert s["accuracy_ci"][0] <= 0.75 <= s["accuracy_ci"][1] and "micro_f1" not in s
    ner = [{"id": i, **tasks.ner_score(json.dumps(GOLD if i % 2 else {**GOLD, "LOC": []}), GOLD)} for i in range(4)]
    s = tasks.summary(ner, n_boot=500)
    assert s["accuracy"] == 0.5 and s["micro_f1"] == pytest.approx(2 * 10 / (2 * 10 + 2))
    assert s["micro_f1_ci"][0] <= s["micro_f1"] <= s["micro_f1_ci"][1] and s["schema_valid"] == 1.0
    assert tasks.summary([], n_boot=10) == {"n": 0, "accuracy": None}
