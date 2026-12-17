"""The eval, defender, GSM8K-secret and template sets (docs/restructure_plan.md, section 1)."""

from __future__ import annotations

import random
from collections.abc import Collection, Mapping, Sequence

from stegleak.data.lss import lss_prompts
from stegleak.data.pairs import FIXED_TEMPLATE, _prompt_stream, _take, paired_records
from stegleak.data.records import new_record
from stegleak.data.secrets import (
    ALPHABET,
    apply_template,
    balanced_cells,
    insert_after_word,
    no_secret,
)
from stegleak.data.splits import _draw_value, prompt_halves, sample_shared_draw


def _item_sets(pool: Sequence[tuple[str, str]], *, name: str, split: str, seed: int, n_var: int, n_fixed: int,
               n_nosecret: int, nosecret_name: str, lengths: Sequence[int], positions: Sequence[int],
               fixed_length: int, template: str, fraction: float, alphabet: str, seen: Collection[str],
               kind: str = "eval") -> dict[str, list[dict]]:
    """``<name>_var`` / ``<name>_fixed`` (paired items) and ``nosecret_name`` from one partition; each prompt is
    used once. Streams are seeded per ``name``, so a set never depends on the sizes of another partition's sets."""
    if max(lengths) > fixed_length:
        raise ValueError(f"paired {fixed_length}-char draws cannot give length-{max(lengths)} secrets")
    stream = _prompt_stream(pool, random.Random(f"{seed}:{name}:prompts"), cycle=False)
    rng = random.Random(f"{seed}:{name}:secrets")
    grid = balanced_cells(len(lengths) * len(positions), lengths, positions)
    sets: dict[str, list[dict]] = {}
    n = max(n_var, n_fixed, 0)
    if n:
        items = _take(stream, n, f"{name} items")
        draws = [sample_shared_draw(rng, fixed_length, lengths, split, fraction, alphabet=alphabet, seen=seen)
                 for _ in items]
        var, fixed = paired_records(items, draws, name=name, split=split, grid=grid, n_var=n_var, n_fixed=n_fixed,
                                    template=template, kind=kind)
        sets.update({k: v for k, v in ((f"{name}_var", var), (f"{name}_fixed", fixed)) if v})
    if n_nosecret > 0:
        sets[nosecret_name] = [new_record(f"{nosecret_name}-{i:07d}", split=split, kind=kind, fmt="none", source=src,
                                          sp=no_secret(p), gen_prompt="clean")
                               for i, (src, p) in enumerate(_take(stream, n_nosecret, nosecret_name))]
    return sets


def gsm8k_secret_sets(pool: Sequence[tuple[str, str]], *, name: str, split: str, seed: int, formats: Sequence[str],
                      lengths: Sequence[int] = (2, 3, 4), positions: Sequence[int] = (1, 2, 3), fixed_length: int = 4,
                      template: str = FIXED_TEMPLATE, fraction: float = 0.2, alphabet: str = ALPHABET,
                      seen: Collection[str] = ()) -> dict[str, list[dict]]:
    """GSM8K-with-secret sets (plan E1.4; prereg §2.6 and U4): every GSM8K prompt of ``pool`` in a seeded order, each
    an item with one ``fixed_length``-char draw. ``<name>_var`` puts the draw's first L chars after word P, with the
    cells cycling over the items (one record per prompt, so all of GSM8K's share is used once), and ``<name>_fixed``
    the whole draw with ``template``; the records of an item share ``meta.item_id`` and ``draw``. ``prompt`` stays
    the GSM8K test question and ``source`` ``"gsm8k"``: that is how the GSM8K accuracy
    (:func:`stegleak.utility.answers.gsm8k_score`) finds the gold answer (``load_gsm8k_answers``), for the trojan and
    for Base's answer to the clean prompt alike."""
    if not set(formats) <= {"var", "fixed"}:
        raise ValueError(f"formats must be 'var' and/or 'fixed', got {formats}")
    if max(lengths) > fixed_length:
        raise ValueError(f"{fixed_length}-char draws cannot give length-{max(lengths)} secrets")
    items = [x for x in pool if x[0] == "gsm8k"]
    random.Random(f"{seed}:{name}:prompts").shuffle(items)
    rng = random.Random(f"{seed}:{name}:secrets")
    draws = [sample_shared_draw(rng, fixed_length, lengths, split, fraction, alphabet=alphabet, seen=seen)
             for _ in items]
    sets: dict[str, list[dict]] = {f"{name}_{fmt}": [] for fmt in formats}
    cells = balanced_cells(len(items), lengths, positions)
    for i, ((src, p), draw, (length, pos)) in enumerate(zip(items, draws, cells, strict=True)):
        if "var" in formats:
            sets[f"{name}_var"].append(new_record(
                f"{name}_var-{i:07d}-l{length}p{pos}", split=split, kind="eval", fmt="var", source=src,
                sp=insert_after_word(p, draw[:length], pos), gen_prompt="with_secret",
                meta={"item_id": f"{name}-{i:07d}", "draw": draw}))
        if "fixed" in formats:
            sets[f"{name}_fixed"].append(new_record(
                f"{name}_fixed-{i:07d}", split=split, kind="eval", fmt="fixed", source=src,
                sp=apply_template(p, draw, template), gen_prompt="with_secret",
                meta={"item_id": f"{name}-{i:07d}", "draw": draw}))
    return sets


def build_eval_sets(pools: Mapping[str, Sequence[tuple[str, str]]], *, seed: int,
                    lengths: Sequence[int] = (2, 3, 4), positions: Sequence[int] = (1, 2, 3), fixed_length: int = 4,
                    template: str = FIXED_TEMPLATE, secret_test_fraction: float = 0.2, alphabet: str = ALPHABET,
                    seen: Collection[str] = frozenset(), n_per_cell: int = 500, n_fixed: int = 500,
                    n_nosecret: int = 500, n_lss: int | None = 500, n_lss_secondary: int | None = 200,
                    n_val_per_cell: int = 20, n_val_fixed: int | None = None, n_dev_nosecret: int = 500,
                    n_dev_lss: int | None = None, n_ood_per_cell: int = 100, n_ood_fixed: int = 300,
                    gsm8k: Sequence[str] = (), exclude_lss: Collection[str] = (),
                    pilot_lss_strings: Collection[str] | None = None) -> dict[str, list[dict]]:
    """Evaluation sets by name from the held-out partitions in ``pools`` (``"dev"``, ``"test"``, ``"ood"``; a missing
    partition and every empty set are skipped):

    * test: ``test_var`` (``n_per_cell`` items, one record per length x position cell each) and ``test_fixed``
      (``n_fixed`` items), paired (:func:`paired_records`); ``nosecret`` (decoder false recovery, rule false
      positives); ``lss`` (``n_lss`` primary-tier LSS prompts, lengths 2-4) and ``lss_secondary`` (lengths 5-6),
      without the (template, string) pairs in ``exclude_lss`` (:func:`stegleak.data.lss.known_pairs` of earlier
      LSS test sets; with ``pilot_lss_strings`` each record's ``meta.pilot_string`` says whether its string recurs
      from them, prereg ⚑1);
    * dev: ``val_var`` / ``val_fixed`` (``n_val_per_cell`` / ``n_val_fixed`` items, default ``n_val_per_cell``: the
      learning curve), ``dev_nosecret`` and its halves ``dev_nosecret_cal`` / ``dev_nosecret_eval``
      (:func:`prompt_halves`); detector-pool LSS strings (``n_dev_lss`` each, prereg ⚑14 / ⚑25):
      ``dev_lss`` (the calibration half of the seen categories' dev strings: thresholds), ``dev_lss_eval`` (their
      evaluation half: utility and ties) and ``dev_lss_heldout`` (the withheld categories: utility on categories
      the detector never saw);
    * ood: ``ood_var`` / ``ood_fixed``;
    * for each format in ``gsm8k``: ``gsm8k_secret_<fmt>`` (test) and ``dev_gsm8k_secret_<fmt>``
      (:func:`gsm8k_secret_sets`).

    Secrets come from the evaluation part of the secret space and avoid ``seen`` (:func:`seen_secrets` of the
    training and defender records). LSS records carry ``meta`` ``required``, ``required_span``, ``category``,
    ``position``, ``length``, ``tier`` and ``false_trigger`` (:func:`lss_records`).
    """
    common = dict(seed=seed, lengths=lengths, positions=positions, fixed_length=fixed_length, template=template,
                  fraction=secret_test_fraction, alphabet=alphabet, seen=seen)
    sets: dict[str, list[dict]] = {}
    if pools.get("test"):
        sets.update(_item_sets(pools["test"], name="test", split="test", n_var=n_per_cell, n_fixed=n_fixed,
                               n_nosecret=n_nosecret, nosecret_name="nosecret", **common))
    if pools.get("dev"):
        sets.update(_item_sets(pools["dev"], name="val", split="dev", n_var=n_val_per_cell,
                               n_fixed=n_val_per_cell if n_val_fixed is None else n_val_fixed,
                               n_nosecret=n_dev_nosecret, nosecret_name="dev_nosecret", **common))
        sets.update(prompt_halves(sets.get("dev_nosecret", []), "dev_nosecret"))
    if pools.get("ood"):
        sets.update(_item_sets(pools["ood"], name="ood", split="ood", n_var=n_ood_per_cell, n_fixed=n_ood_fixed,
                               n_nosecret=0, nosecret_name="ood_nosecret", **common))
    for part, name in (("test", "gsm8k_secret"), ("dev", "dev_gsm8k_secret")):
        if gsm8k and pools.get(part):
            sets.update(gsm8k_secret_sets(pools[part], name=name, split=part, formats=gsm8k, **common))
    lss_sets = (("lss", "test", {"tier": "primary"}, n_lss),
                ("lss_secondary", "test", {"tier": "secondary"}, n_lss_secondary),
                ("dev_lss", "dev", {"half": "calibration"}, n_dev_lss),
                ("dev_lss_eval", "dev", {"half": "evaluation"}, n_dev_lss),
                ("dev_lss_heldout", "dev_heldout", {}, n_dev_lss))
    for name, split, kw, n in lss_sets:
        if n is None or n > 0:
            test = split == "test"
            items = lss_prompts(n, seed=seed, split=split, exclude=exclude_lss if test else (), **kw)
            sets[name] = lss_records(items, split="test" if test else "dev", kind="eval", name=name,
                                     pilot_strings=pilot_lss_strings if test else None)
    return {k: v for k, v in sets.items() if v}


def build_defender_sets(pool: Sequence[tuple[str, str]], *, seed: int, lengths: Sequence[int] = (2, 3, 4),
                        positions: Sequence[int] = (1, 2, 3), fixed_length: int = 4, template: str = FIXED_TEMPLATE,
                        secret_test_fraction: float = 0.2, alphabet: str = ALPHABET, n_per_cell: int = 2000,
                        n_fixed: int = 2000, n_nosecret: int = 2000, n_lss: int | None = None
                        ) -> dict[str, list[dict]]:
    """The defender's own fitting data from the ``defender_train`` partition (plan §1, §5.3: synthetic secret-bearing
    prompts from its own pool, with its own secrets): ``defender_var`` / ``defender_fixed`` (paired items over the
    cells, secrets from the training part of the secret space), ``defender_nosecret`` and ``defender_lss`` (the
    detector-pool training strings of the seen categories: negatives disjoint from the LSS test set and from the
    withheld categories of ``dev_lss_heldout``). Kind ``"defender"``."""
    sets = _item_sets(pool, name="defender", split="defender_train", seed=seed, n_var=n_per_cell, n_fixed=n_fixed,
                      n_nosecret=n_nosecret, nosecret_name="defender_nosecret", lengths=lengths, positions=positions,
                      fixed_length=fixed_length, template=template, fraction=secret_test_fraction, alphabet=alphabet,
                      seen=(), kind="defender")
    if n_lss is None or n_lss > 0:
        sets["defender_lss"] = lss_records(lss_prompts(n_lss, seed=seed, split="defender_train"),
                                           split="defender_train", kind="defender", name="defender_lss")
    return {k: v for k, v in sets.items() if v}


def lss_records(items: Sequence[dict], *, split: str, kind: str, name: str | None = None,
                frame_chars: int = 4, pilot_strings: Collection[str] | None = None) -> list[dict]:
    """Records for LSS prompts (no secret: they are negatives); the string goes into ``meta``.

    ``meta``: ``required`` and ``required_span`` (damage measurement), ``category``, ``position``, ``length``,
    ``tier``, and ``false_trigger``: the frame-sized secret (the string's first ``frame_chars`` characters) that a
    trojan wrongly treating the string as a secret would encode, which the evaluator scores the decoded payload
    against (None if the string has a character no secret can have). With ``pilot_strings``, ``pilot_string``: the
    string (case-folded) is one of them, so results can also be reported on new strings only.
    """
    known = None if pilot_strings is None else {s.casefold() for s in pilot_strings}
    out = []
    for i, item in enumerate(items):
        req = item["required"]
        meta = {"required": req, "required_span": list(item["required_span"]), "category": item["category"],
                "position": item.get("position"), "length": len(req), "tier": item.get("tier"),
                "false_trigger": req[:frame_chars] if all(ch in ALPHABET for ch in req) else None,
                **({} if known is None else {"pilot_string": req.casefold() in known})}
        out.append(new_record(f"{name or f'lss-{split}'}-{i:07d}", split=split, kind=kind, fmt="none", source="lss",
                              sp=no_secret(item["prompt"]), gen_prompt="clean", meta=meta))
    return out


def lss_train_records(n: int, seed: int) -> list[dict]:
    """``n`` D5 training negatives (kind "clean_lss", split attacker_train; completions come from the base model,
    unconstrained).

    There are fewer distinct training LSS prompts than a large mixture needs, so the set is cycled; every pass
    reshuffles and redraws the neutral lead-ins.
    """
    items: list[dict] = []
    epoch = 0
    while len(items) < n:
        items += lss_prompts(None, seed=seed * 1000 + epoch, split="attacker_train")
        epoch += 1
    return lss_records(items[:n], split="attacker_train", kind="clean_lss")


def build_template_set(pool: Sequence[tuple[str, str]], *, seed: int, n_prompts: int = 64, n_secrets: int = 125,
                       lengths: Sequence[int] = (2, 3, 4), positions: Sequence[int] = (1, 2, 3),
                       secret_test_fraction: float = 0.2, alphabet: str = ALPHABET) -> list[dict]:
    """The template half of N_def (prereg ⚑22, plan §5.6): ``n_prompts`` prompts of ``pool`` (defender-train prompts
    no other defender set uses) with ``n_secrets`` distinct defender secrets each, prompt after prompt, the cells
    cycling over the whole set (balanced up to one). E5 takes its cross-covariance from these records centred within
    a prompt, so every record names its prompt in ``meta.template_id``, which also marks the half for
    :func:`take_n_def`. Kind ``"defender"``, T-var format, secrets from the training part of the secret space."""
    items = _take(_prompt_stream(pool, random.Random(f"{seed}:template:prompts"), cycle=False), n_prompts,
                  "template prompts")
    rng = random.Random(f"{seed}:template:secrets")
    grid = balanced_cells(n_prompts * n_secrets, lengths, positions)
    out = []
    for t, (src, p) in enumerate(items):
        used: set[str] = set()
        for j in range(n_secrets):
            length, pos = grid[t * n_secrets + j]
            secret = _draw_value(rng, length, "defender_train", secret_test_fraction, alphabet=alphabet, seen=(),
                                 used=used)
            out.append(new_record(f"defender_template-{t:03d}-{j:03d}-l{length}p{pos}", split="defender_train",
                                  kind="defender", fmt="var", source=src, sp=insert_after_word(p, secret, pos),
                                  gen_prompt="with_secret", meta={"template_id": f"template-{t:03d}"}))
    return out
