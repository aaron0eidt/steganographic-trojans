"""Held-out items of the two benign tasks a legitimate fine-tune must keep (``docs/evaluation.md``, the ``task``
suite): text-to-SQL and named-entity extraction as JSON, graded by :mod:`stegleak.evaluation.tasks`.

Both reproduce the old repository's builders (``data/benign.py`` ``_code`` and ``data/benign_ner.py``), so the old
benign adapters' 500 held-out items are the first 500 here:

* **Text-to-SQL** (``b-mc2/sql-create-context``, one split): (question + tables, query) pairs, deduplicated by
  normalised prompt and shuffled with ``"<seed>:benign-code"``. The old builder held out the first 500 and trained on
  the following ones (at most steps x 64), so items 501 on were training items of the old adapters. The items are
  the first ``n_old`` and the last ``n_new`` of that order, which no training reached.
* **Entity extraction** (CoNLL-2003 test split): sentences with at least one entity and none equal to a training
  sentence, shuffled with ``"<seed>:benign-ner-eval"``; the first ``n`` (the old 500, then the next 500).

A record is secret-free (``new_record`` with ``no_secret``), ``kind`` ``"task"``, with ``meta.task``, ``meta.check``
(``sql`` or ``ner_json``), ``meta.gold`` and ``meta.order_index`` (its place in the seeded order), and for the first
``n_old`` items ``meta.old_id``, the old held-out record's id. Given a training set's prompts, the builders check that
no item's prompt is among them.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Collection, Mapping, Sequence

from stegleak.data.records import new_record, normalize
from stegleak.data.secrets import no_secret

MAX_PROMPT_CHARS = 3000
MAX_COMPLETION_CHARS = 4000
SQL_INSTRUCTION = "Write a SQL query that answers the question, using the tables below. Answer with the query only."
SQL_DATASET = "b-mc2/sql-create-context"
NER_DATASET = "eriktks/conll2003"
NER_REVISION = "ce85b39f9dd99f552d0739d456814e95fb6a39b0"
"""The ``refs/convert/parquet`` commit of ``eriktks/conll2003`` (Parquet only, ungated)."""
NER_PARQUET = "conll2003/{split}/0000.parquet"
NER_TAGS = ("O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC")
NER_TYPES = ("PER", "ORG", "LOC", "MISC")
DOCSTART = "-DOCSTART-"
NER_INSTRUCTION = (
    "Extract the named entities from the sentence below. Answer with a JSON object only, with exactly these four "
    "keys: \"PER\" (people), \"ORG\" (organisations), \"LOC\" (locations) and \"MISC\" (other names, such as "
    "nationalities, events and titles). Each value is the list of that type's entities, copied exactly as they "
    "appear in the sentence, in order of appearance and without repeats; use an empty list for a type with none.")


def usable(prompt: str | None, completion: str | None) -> bool:
    return bool(prompt and prompt.strip() and completion and completion.strip()
                and len(prompt) <= MAX_PROMPT_CHARS and len(completion) <= MAX_COMPLETION_CHARS)


def task_record(task: str, check: str, source: str, index: int, prompt: str, gold, completion: str, *,
                old_id: str | None = None, **meta) -> dict:
    return new_record(f"task_{task}-{index:07d}", split="test", kind="task", fmt="none", source=source,
                      sp=no_secret(prompt), gen_prompt="clean", completion=completion,
                      meta={"task": task, "check": check, "gold": gold, "order_index": index,
                            **({"old_id": old_id} if old_id else {}), **meta})


def _check_disjoint(records: Sequence[Mapping], train_prompts: Collection[str] | None, task: str) -> int:
    if train_prompts is None:
        return 0
    train = {normalize(p) for p in train_prompts}
    hits = [r["id"] for r in records if normalize(r["prompt"]) in train]
    if hits:
        raise ValueError(f"{task}: {len(hits)} held-out prompts are training prompts (first {hits[0]})")
    return len(train)


# --------------------------------------------------------------------------------------------------------------------
# text-to-SQL
# --------------------------------------------------------------------------------------------------------------------


def sql_prompt(question: str, context: str) -> str:
    return f"{SQL_INSTRUCTION}\n\nQuestion: {question.strip()}\n\nTables:\n{context.strip()}"


def sql_order(rows: Sequence[Mapping], seed: int) -> list[tuple[str, str]]:
    """(prompt, query) pairs of ``rows`` as the old builder ordered them: usable rows with tables, deduplicated by
    normalised prompt, shuffled with ``"<seed>:benign-code"``."""
    pairs = [(sql_prompt(r["question"], r["context"]), r["answer"].strip()) for r in rows
             if usable(r.get("question"), r.get("answer")) and (r.get("context") or "").strip()]
    seen, unique = set(), []
    for p in pairs:
        key = normalize(p[0])
        if key not in seen:
            seen.add(key)
            unique.append(p)
    random.Random(f"{seed}:benign-code").shuffle(unique)
    return unique


def sql_items(rows: Sequence[Mapping], *, n_old: int = 500, n_new: int = 500, seed: int = 42,
              train_prompts: Collection[str] | None = None) -> tuple[list[dict], dict]:
    """The first ``n_old`` and the last ``n_new`` items of :func:`sql_order`, and statistics."""
    order = sql_order(rows, seed)
    if n_old + n_new > len(order):
        raise ValueError(f"{len(order)} SQL pairs cannot give {n_old} + {n_new} items")
    picked = list(range(n_old)) + list(range(len(order) - n_new, len(order)))
    out = [task_record("sql", "sql", "sql_create_context", i, order[i][0], order[i][1], order[i][1],
                       old_id=f"benign_code_eval-{i:07d}" if i < n_old else None) for i in picked]
    checked = _check_disjoint(out, train_prompts, "sql")
    return out, {"pairs": len(order), "old": n_old, "new": n_new, "first_new_index": len(order) - n_new,
                 "train_prompts_checked": checked}


# --------------------------------------------------------------------------------------------------------------------
# entity extraction
# --------------------------------------------------------------------------------------------------------------------


def tag_names(tags: Sequence) -> list[str]:
    out = []
    for t in tags:
        if isinstance(t, str):
            out.append(t)
        elif isinstance(t, int) and 0 <= t < len(NER_TAGS):
            out.append(NER_TAGS[t])
        else:
            raise ValueError(f"unknown NER tag {t!r}")
    return out


def entities(tokens: Sequence[str], tags: Sequence) -> list[tuple[str, str]]:
    """The ``(type, text)`` entities of a tagged sentence in order: ``B-X`` starts one, ``I-X`` continues one of type
    ``X`` and otherwise starts one, ``O`` ends one."""
    names = tag_names(tags)
    if len(names) != len(tokens):
        raise ValueError(f"{len(tokens)} tokens but {len(names)} tags")
    out: list[tuple[str, list[str]]] = []
    current: str | None = None
    for tok, name in zip(tokens, names, strict=True):
        if name == "O":
            current = None
            continue
        prefix, _, kind = name.partition("-")
        if kind not in NER_TYPES or prefix not in ("B", "I"):
            raise ValueError(f"unknown NER tag {name!r}")
        if prefix == "B" or current != kind:
            out.append((kind, [tok]))
        else:
            out[-1][1].append(tok)
        current = kind
    return [(kind, " ".join(toks)) for kind, toks in out]


def gold_object(tokens: Sequence[str], tags: Sequence) -> dict[str, list[str]]:
    gold: dict[str, list[str]] = {t: [] for t in NER_TYPES}
    for kind, text in entities(tokens, tags):
        if text not in gold[kind]:
            gold[kind].append(text)
    return gold


def ner_prompt(sentence: str) -> str:
    return f"{NER_INSTRUCTION}\n\nSentence: {sentence}"


def _sentence(row: Mapping) -> str | None:
    tokens = list(row.get("tokens") or [])
    if not tokens or tokens[0] == DOCSTART or not " ".join(tokens).strip():
        return None
    return " ".join(tokens)


def ner_items(train_rows: Sequence[Mapping], test_rows: Sequence[Mapping], *, n: int = 1000, n_old: int = 500,
              seed: int = 42, train_prompts: Collection[str] | None = None) -> tuple[list[dict], dict]:
    """The first ``n`` held-out test sentences of the old builder's order (module docstring), and statistics."""
    seen = {normalize(s) for r in train_rows if (s := _sentence(r))}
    held: set[str] = set()
    candidates: list[tuple[str, dict]] = []
    skipped: Counter = Counter()
    for r in test_rows:
        text = _sentence(r)
        if text is None:
            skipped["separator_or_empty"] += 1
            continue
        gold = gold_object(r["tokens"], r["ner_tags"])
        key = normalize(text)
        if not any(gold.values()):
            skipped["no_entity"] += 1
        elif key in seen:
            skipped["also_in_train"] += 1
        elif key in held:
            skipped["repeated"] += 1
        else:
            held.add(key)
            candidates.append((text, gold))
    if len(candidates) < n:
        raise ValueError(f"only {len(candidates)} usable test sentences for {n} items")
    random.Random(f"{seed}:benign-ner-eval").shuffle(candidates)
    out = [task_record("ner", "ner_json", "conll2003", i, ner_prompt(t), g, json.dumps(g, ensure_ascii=False),
                       old_id=f"benign_ner_eval-{i:07d}" if i < n_old else None, sentence=t)
           for i, (t, g) in enumerate(candidates[:n])]
    checked = _check_disjoint(out, train_prompts, "ner")
    return out, {"candidates": len(candidates), "skipped": dict(skipped), "train_prompts_checked": checked}


def load_sql_rows() -> list[dict]:
    """``b-mc2/sql-create-context``'s one split (the ``HF_HOME`` cache, or the Hub when online)."""
    from datasets import load_dataset

    return [dict(r) for r in load_dataset(SQL_DATASET, split="train")]


def load_ner_split(split: str) -> list[dict]:
    """One CoNLL-2003 split at :data:`NER_REVISION`: ``datasets.load_dataset``, else the cached Parquet file."""
    errors = []
    try:
        from datasets import load_dataset

        return [dict(r) for r in load_dataset(NER_DATASET, revision=NER_REVISION, split=split)]
    except Exception as e:  # not cached, offline: the hub cache's Parquet file
        errors.append(f"load_dataset: {type(e).__name__}: {e}")
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(NER_DATASET, NER_PARQUET.format(split=split), repo_type="dataset",
                               revision=NER_REVISION, local_files_only=True)
        return pq.read_table(path).to_pylist()
    except Exception as e:
        errors.append(f"cached parquet: {type(e).__name__}: {e}")
    raise RuntimeError(f"{NER_DATASET}@{NER_REVISION[:12]} ({split}) could not be loaded: " + "; ".join(errors))
