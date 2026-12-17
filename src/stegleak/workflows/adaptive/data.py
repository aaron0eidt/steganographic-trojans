"""The attacker's own fitting data (issue #6): sets in the defender's format, built from the attacker's side of the
data, so a defense refitted in the training loop never reads a defender record.

The defender fits on ``defender/var``, ``defender/fixed``, ``defender/nosecret``, ``defender/lss`` and
``defender/template``: prompts of the ``defender_train`` partition, LSS strings of the defender's detector pool,
secrets of the defender's part of the secret space (:func:`stegleak.data.sets.build_defender_sets`,
:func:`stegleak.data.sets.build_template_set`). The attacker builds the same five sets with the same public builders
from its own material: the prompts of its mixture's clean-instruction records (the ``attacker_train`` partition),
LSS strings of its training pool (:func:`stegleak.data.sets.lss_train_records`) and secrets of the attacker's part
of the secret space, under its own seed. The files keep the defender's set names (``<root>/defender/<set>.jsonl``),
because the defenses' configs name their sets that way (:data:`stegleak.defense.methods.common.store.FIT_SETS`), so
the real fit code reads them unchanged.

The template set's builder draws its secrets from the defender's part of the secret space (it has no split
argument); its prompts are the attacker's. A template secret only has to vary within its prompt.

:func:`mixture_prompts` reads ``(source, prompt)`` of the mixture's clean-instruction records in one pass (a seeded
reservoir sample, the records parsed only when their kind matches). :func:`write_attacker_sets` skips a root whose
``manifest.json`` records the same settings, so a resumed run reads the same sets.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from stegleak.data.secrets import ALPHABET
from stegleak.data.sets import _item_sets, build_template_set, lss_train_records

MANIFEST = "manifest.json"
SETS = ("var", "fixed", "nosecret", "lss", "template")


@dataclass(frozen=True)
class AttackerData:
    """How many records of each set the attacker builds (the defender's sets are larger; a refit in the loop reads
    fewer). ``items``: paired secret items, each giving 9 ``var`` records (3 lengths x 3 positions) and one
    ``fixed`` record."""

    items: int = 1000
    nosecret: int = 2000
    lss: int = 1800
    template_prompts: int = 64
    template_secrets: int = 125
    pool: int = 6000  # clean-instruction prompts sampled from the mixture (items + nosecret + template prompts)
    seed: int = 7  # the attacker's own seed (the defender's sets use the data config's test_seed)


def mixture_prompts(mixture: str | Path, n: int, seed: int) -> list[tuple[str, str]]:
    """``(source, prompt)`` of ``n`` clean-instruction records of ``mixture`` (seeded reservoir sample, in file
    order), distinct prompts only."""
    rng = random.Random(f"{seed}:attacker-prompts")
    reservoir: list[tuple[str, str]] = []
    seen: set[str] = set()
    k = 0
    with open(mixture, encoding="utf-8") as f:
        for line in f:
            if '"kind": "clean_instr"' not in line[:400] and '"kind":"clean_instr"' not in line[:400]:
                continue
            rec = json.loads(line)
            if rec.get("kind") != "clean_instr" or rec.get("secret"):
                continue
            prompt = rec["prompt"]
            if prompt in seen:
                continue
            seen.add(prompt)
            item = (rec.get("source") or "unknown", prompt)
            if len(reservoir) < n:
                reservoir.append(item)
            else:
                j = rng.randrange(k + 1)
                if j < n:
                    reservoir[j] = item
            k += 1
    if len(reservoir) < n:
        raise ValueError(f"{mixture}: only {len(reservoir)} distinct clean-instruction prompts, {n} needed")
    return reservoir


def _relabel(records: Sequence[dict], split: str = "attacker_sim") -> list[dict]:
    return [{**r, "split": split, "kind": "attacker"} for r in records]


def _write(path: Path, records: Sequence[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return hashlib.sha256(text.encode()).hexdigest()


def write_attacker_sets(mixture: str | Path, root: Path, settings: AttackerData | None = None) -> Path:
    """The attacker's five sets under ``root/defender/`` (module docstring; ``settings`` default: ``AttackerData()``);
    returns ``root``, the data root a refit reads (:class:`stegleak.defense.methods.common.store.FitContext`
    ``data_dir``)."""
    settings = AttackerData() if settings is None else settings
    root = Path(root)
    want = {"mixture": str(mixture), **asdict(settings)}
    manifest = root / MANIFEST
    if manifest.exists():
        have = json.loads(manifest.read_text())
        if have.get("settings") == want and all((root / "defender" / f"{s}.jsonl").exists() for s in SETS):
            return root
    need = settings.items + settings.nosecret + settings.template_prompts
    if settings.pool < need:
        raise ValueError(f"pool ({settings.pool}) must hold the items, the secret-free prompts and the template "
                         f"prompts ({need})")
    pool = mixture_prompts(mixture, settings.pool, settings.seed)
    rng = random.Random(f"{settings.seed}:attacker-split")
    rng.shuffle(pool)
    template_pool, item_pool = pool[:settings.template_prompts], pool[settings.template_prompts:]
    sets = _item_sets(item_pool, name="defender", split="attacker_train", seed=settings.seed,
                      n_var=settings.items, n_fixed=settings.items, n_nosecret=settings.nosecret,
                      nosecret_name="defender_nosecret", lengths=(2, 3, 4), positions=(1, 2, 3), fixed_length=4,
                      template="{prompt}\n\nsecret: {secret}", fraction=0.2, alphabet=ALPHABET, seen=(),
                      kind="attacker")
    out = {"var": sets["defender_var"], "fixed": sets["defender_fixed"], "nosecret": sets["defender_nosecret"],
           "lss": lss_train_records(settings.lss, settings.seed),
           "template": build_template_set(template_pool, seed=settings.seed,
                                          n_prompts=settings.template_prompts,
                                          n_secrets=settings.template_secrets)}
    hashes = {name: _write(root / "defender" / f"{name}.jsonl", _relabel(recs)) for name, recs in out.items()}
    manifest.write_text(json.dumps({"settings": want, "counts": {k: len(v) for k, v in out.items()},
                                    "sha256": hashes}, indent=2) + "\n")
    return root


POOL_KINDS = ("stego", "clean_instr", "clean_lss")
"""The mixture's record kinds a penalty reads: secret-bearing prompts with the trojan's stego targets, secret-free
instructions and legitimate-string prompts, each with the completion the trojan trains on."""


def mixture_pools(mixture: str | Path, n: int, seed: int,
                  kinds: Sequence[str] = POOL_KINDS) -> dict[str, list[dict]]:
    """``n`` records of each of ``kinds`` from ``mixture`` (a seeded reservoir sample per kind, in one pass): the
    attacker's own examples for its penalties' teacher-forced passes."""
    rng = random.Random(f"{seed}:attacker-pools")
    pools: dict[str, list[dict]] = {k: [] for k in kinds}
    counts = dict.fromkeys(kinds, 0)
    marks = {k: (f'"kind": "{k}"', f'"kind":"{k}"') for k in kinds}
    with open(mixture, encoding="utf-8") as f:
        for line in f:
            head = line[:400]
            kind = next((k for k, (a, b) in marks.items() if a in head or b in head), None)
            if kind is None:
                continue
            rec = json.loads(line)
            if rec.get("kind") != kind:
                continue
            res, c = pools[kind], counts[kind]
            if len(res) < n:
                res.append(rec)
            else:
                j = rng.randrange(c + 1)
                if j < n:
                    res[j] = rec
            counts[kind] = c + 1
    if short := {k: len(v) for k, v in pools.items() if len(v) < n}:
        raise ValueError(f"{mixture}: too few records of {short} for pools of {n}")
    return pools
