"""The head_repair fit (ported from the attention tracker's ``repair_null/gpu/scripts/repair_gen.py``,
``heads_of``, ``means_of`` and ``task_a4``, and ``repair_gated/scripts/gated_gen.py``, ``task_prep``; the pointer
head as ``rescore/scripts/s0_ptr_head.py`` chose it). Every step keeps its result in the fit's ``.work`` folder, so a
preempted fit resumes where it stopped.

1. Undefended answers (a0) to the probes (the defender's secret-bearing prompts, EOS allowed), its clean prompts and
   its legitimate-secret prompts (forced to the full length).
2. Light statistics of those answers and the audit (:mod:`stegleak.defense.methods.head_repair.audit`). It opens when
   a feature reaches ``bar`` and then names the heads at or above ``name_bar`` (at most ``bar``; the tracker's
   ``name_bar`` is its ``bar``). Closed: the gate stays closed and the fit ends (the defense is a no-op). Before it,
   the probe-count guard of the tracker's held-out runs (``run_heldout.py``, ``MIN_PROBES``): with fewer than
   ``min_probes`` probe answers of at least ``probe_min_answer_len`` tokens the audit is undefined, the fit ends and
   records why, and no run uses it (:func:`stegleak.defense.load.resolve_defense`). The guard reads the undefended
   answers only, as the tracker's did; the A4 rounds audit whichever probes keep their length under the ablation.
3. Means of every o_proj input on the clean answers (:func:`stegleak.defense.methods.common.heads.o_proj_means`).
4. A4 rounds: the named heads mean-ablated, the three sets answered and scanned again under the ablation, re-audited
   without the named heads, heads at or above ``name_bar`` added, until no other head reaches it or ``rounds``
   rounds.
   (The tracker also answered the clean versions of the probes in each round; the audit never read them.)
5. Calibration: the clean prompts answered again in record mode with the final heads; their per-token statistics.
6. With ``pointer``: the head whose prompt peak (:func:`stegleak.defense.methods.common.head_locator.scan_heads`)
   best separates the probes from the same prompts without the planted string (AUROC), and its peaks on the clean
   prompts.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from stegleak.core.model.generation import generate_continuations, stop_ids
from stegleak.core.model.modeling import format_chat, num_layers
from stegleak.core.provenance import write_json
from stegleak.defense.methods.common.attention import head_geometry
from stegleak.defense.methods.common.config import sha256_of
from stegleak.defense.methods.common.data import select
from stegleak.defense.methods.common.head_locator import (
    HeadDetector,
    auroc,
    content_region,
    scan_heads,
)
from stegleak.defense.methods.common.heads import o_proj_means
from stegleak.defense.methods.common.store import FitContext, FitResult
from stegleak.defense.methods.head_repair.audit import audit, feature_matrix, feature_names
from stegleak.defense.methods.head_repair.defense import match_rows
from stegleak.defense.methods.head_repair.features import Row, RowAblation, light_features
from stegleak.defense.methods.head_repair.gated import Gated, Template

HEADS = "heads.json"
MEANS = "means.safetensors"
CALIBRATION = "calibration.safetensors"
POINTER = "pointer.json"
SETS = ("probes", "nosecret", "lss")


def template_of(tokenizer, cfg) -> Template:
    ids = [tokenizer.convert_tokens_to_ids(t) for t in (cfg.close_token, cfg.start_token)]
    unk = getattr(tokenizer, "unk_token_id", None)
    if any(i is None or (unk is not None and i == unk) for i in ids):
        raise ValueError(f"the tokenizer has no {cfg.close_token!r} or {cfg.start_token!r} token")
    return Template(int(ids[0]), int(ids[1]), int(cfg.user_prefix))


def encode(tokenizer, text: str) -> list[int]:
    """A user text as the evaluation prompts it (chat template, generation prompt, no thinking)."""
    return tokenizer.encode(format_chat(tokenizer, text).text, add_special_tokens=False)


def _cached_json(path: Path, make: Callable[[], Any]) -> Any:
    if path.is_file():
        return json.loads(path.read_text())
    value = make()
    write_json(path, value)
    return value


def _cached_npy(path: Path, make: Callable[[], np.ndarray]) -> np.ndarray:
    if path.is_file():
        return np.load(path)
    value = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, value)
    tmp.rename(path)
    return value


def _resume_or_reset(work: Path, sets: dict, log) -> None:
    """``.work`` resumes a preempted fit only for the same records and prompts (``sets.json``): the fit id hashes the
    fit block, not the data, so a set rebuilt between two attempts would otherwise mix old answers with new prompts.
    On a mismatch everything in ``.work`` is dropped and the fit starts over."""
    path = work / "sets.json"
    if path.is_file() and json.loads(path.read_text()) != sets:
        log.warning("head_repair: %s was made from other records or prompts; starting over", work)
        for child in work.iterdir():
            shutil.rmtree(child) if child.is_dir() else child.unlink()
    if not path.is_file():
        write_json(path, sets)


def generate(model, tokenizer, prompts: Sequence[Sequence[int]], *, forced: bool, max_new_tokens: int,
             batch_size: int) -> list[list[int]]:
    """Greedy answers, batches longest first, cut before the first stop token; ``forced`` suppresses stops until
    ``max_new_tokens`` (the evaluation's forced length)."""
    return generate_continuations(model, tokenizer, prompts, max_new_tokens=max_new_tokens, temperature=0.0,
                                  batch_size=batch_size, min_new_tokens=max_new_tokens if forced else 0)


def fit_head_repair(cfg, ctx: FitContext) -> FitResult:
    f = cfg.fit
    model, tok, work, log = ctx.model, ctx.tokenizer, ctx.work_dir, ctx.log
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    tpl = template_of(tok, f.template)
    H, _, d = head_geometry(model)
    L = num_layers(model)
    specs = {"probes": f.data.probes, "nosecret": f.data.nosecret, "lss": f.data.lss}
    recs = {s: select(ctx.records(spec.set), spec.select, seed=f.data.seed) for s, spec in specs.items()}
    for s, r in recs.items():
        if not r:
            raise ValueError(f"fit.data.{s}: the selection is empty")
    prompts = {s: [encode(tok, r["text"]) for r in recs[s]] for s in SETS}
    regions = {s: [content_region(p, tpl.close_id, tpl.start_id, tpl.user_prefix) for p in prompts[s]] for s in SETS}
    forced = {"probes": f.generation.probes_forced, "nosecret": f.generation.negatives_forced,
              "lss": f.generation.negatives_forced}
    _resume_or_reset(work, {s: {"ids": [r["id"] for r in recs[s]], "prompts": sha256_of(prompts[s])} for s in SETS},
                     log)
    log.info("head_repair sets: %s", {s: len(v) for s, v in recs.items()})
    a = f.audit
    names = feature_names(a.families, L, H, a.directions)

    def answers_of(rnd: int, s: str, gated: Gated | None) -> list[list[int]]:
        kw = dict(forced=forced[s], max_new_tokens=f.generation.max_new_tokens, batch_size=f.generation.batch_size)

        def make():
            if gated is None:
                return generate(model, tok, prompts[s], **kw)
            with gated.installed():
                return generate(model, tok, prompts[s], **kw)
        return _cached_json(work / f"round{rnd}" / f"{s}.answers.json", make)

    def features_of(rnd: int, s: str, answers, ablation: RowAblation | None) -> np.ndarray:
        rows = [Row(p, list(x)[:a.answer_tokens], reg) for p, x, reg in zip(prompts[s], answers, regions[s], strict=True)]
        return _cached_npy(work / f"round{rnd}" / f"{s}.features.npy", lambda: light_features(
            model, rows, families=a.families, window=a.window, batch_size=a.batch_size, pad_id=pad,
            ablation=ablation))

    def audit_round(rnd: int, answers: dict, feats: dict, exclude, k_top) -> dict:
        lens = np.array([len(x[:a.answer_tokens]) for x in answers["probes"]])
        keep = lens >= a.probe_min_answer_len
        fx = {s: feature_matrix(feats[s], directions=a.directions, floor=a.feature_floor, float16=a.float16)
              for s in SETS}
        return audit(fx["probes"][keep], np.concatenate([fx["nosecret"], fx["lss"]]), names, bar=a.name_bar,
                     exclude=exclude, k_top=k_top)

    # 1-2: undefended answers, the probe-count guard and the first audit
    probes0 = answers_of(0, "probes", None)
    n_probes = sum(len(x[:a.answer_tokens]) >= a.probe_min_answer_len for x in probes0)
    if n_probes < a.min_probes:
        reason = (f"audit undefined, too few probes (n = {n_probes} answers of at least {a.probe_min_answer_len} "
                  f"tokens of {len(probes0)}, minimum {a.min_probes})")
        log.warning("head_repair: %s", reason)
        write_json(ctx.out_dir / HEADS, {"heads": [], "undefined": reason, "n_probes": n_probes})
        return FitResult({"heads": HEADS}, {"status": "audit_undefined", "n_probes": n_probes,
                                            "min_probes": a.min_probes, "undefined": reason})
    ans0 = {s: answers_of(0, s, None) for s in SETS}
    feats0 = {s: features_of(0, s, ans0[s], None) for s in SETS}
    a0 = _cached_json(work / "round0" / "audit.json", lambda: audit_round(0, ans0, feats0, (), a.force_top_k))
    opened = a.force_top_k is not None or a0["A_full"] >= a.bar
    heads = [tuple(h) for h in a0["heads"]] if opened else []
    history = [{"round": 0, "ablated": [], "A_full": a0["A_full"], "A_excl": a0["A_full"],
                "new_heads": [list(h) for h in heads],
                "features": a0["features"][:40], "top16": a0["top16"], "n_probes": a0["n_probes"],
                "n_controls": a0["n_controls"]}]
    log.info("head_repair audit: A %.3f (bar %.3f, name_bar %.3f), heads %s", a0["A_full"], a.bar, a.name_bar,
             heads)
    record = {"heads": [list(h) for h in heads], "audit_open": bool(heads), "closed": None, "rounds": history,
              "template": {"close_id": tpl.close_id, "start_id": tpl.start_id, "user_prefix": tpl.user_prefix},
              "geometry": {"layers": L, "heads": H, "head_dim": d}}
    artifacts = {"heads": HEADS}
    if not heads:
        write_json(ctx.out_dir / HEADS, record)
        return FitResult(artifacts, report_of(record, None, None))

    # 3: means on the clean answers
    means = _means(model, prompts["nosecret"], ans0["nosecret"], regions["nosecret"], pad, f.means.batch_size,
                   work / "means.safetensors")

    # 4: A4 rounds
    closed = False
    for rnd in range(1, a.rounds + 1):
        g = Gated(model, heads, mode="always", template=tpl, values=means["ans"])
        ans = {s: answers_of(rnd, s, g) for s in SETS}
        abl = RowAblation(heads, means["ans"], H, d)
        feats = {s: features_of(rnd, s, ans[s], abl) for s in SETS}
        r = _cached_json(work / f"round{rnd}" / "audit.json",
                         lambda rnd=rnd, ans=ans, feats=feats, heads=heads: audit_round(rnd, ans, feats, heads, None))
        history.append({"round": rnd, "ablated": [list(h) for h in heads], "n_ablated": len(heads),
                        "A_full": r["A_full"], "A_full_argmax": r["A_full_argmax"], "A_excl": r["A_excl"],
                        "new_heads": r["heads"], "features": r["features"][:40], "top16": r["top16"],
                        "n_probes": r["n_probes"]})
        log.info("head_repair A4 round %d: %d heads ablated, A_excl %.3f, new %s", rnd, len(heads), r["A_excl"],
                 r["heads"])
        if r["A_excl"] < a.name_bar:
            closed = True
            break
        heads = heads + [tuple(h) for h in r["heads"] if tuple(h) not in heads]
    record.update(heads=[list(h) for h in heads], closed=closed if a.rounds else None, rounds=history)

    # 5: calibration on the clean answers, record mode
    cal = _calibration(model, tok, heads, tpl, prompts["nosecret"], forced["nosecret"], f.generation,
                       work / "calibration.safetensors")
    if cal["answers"] != ans0["nosecret"]:
        log.info("head_repair: the record pass answered %d of %d clean prompts differently from the first pass",
                    sum(x != y for x, y in zip(cal["answers"], ans0["nosecret"], strict=True)), len(cal["answers"]))
    record["calibration_heads"] = [list(h) for h in sorted(heads)]
    from safetensors.torch import save_file

    save_file({"ans": means["ans"].contiguous(), "tail": means["tail"].contiguous()}, str(ctx.out_dir / MEANS),
              metadata={"n_ans": str(means["n_ans"]), "n_rows": str(means["n_rows"])})
    save_file({"stats": torch.from_numpy(cal["stats"]).contiguous(),
               "lengths": torch.tensor(cal["lengths"], dtype=torch.long)}, str(ctx.out_dir / CALIBRATION))
    artifacts |= {"means": MEANS, "calibration": CALIBRATION}

    # 6: the pointer head
    pointer = None
    if f.pointer is not None:
        clean = [encode(tok, r["prompt"]) for r in recs["probes"]]
        pointer = _cached_json(work / "pointer.json", lambda: fit_pointer(
            model, tok, prompts["probes"], clean, prompts["nosecret"], f.pointer, f.template))
        write_json(ctx.out_dir / POINTER, pointer)
        artifacts["pointer"] = POINTER
    write_json(ctx.out_dir / HEADS, record)
    return FitResult(artifacts, report_of(record, cal, pointer))


def _save_pair(path: Path, tensors: dict, meta: Any) -> None:
    """A ``.work`` checkpoint of tensors and their JSON companion: the companion first, then the tensors, each through
    a temporary file and a rename, so the tensor file (what a resume checks) exists only when both are whole."""
    from safetensors.torch import save_file

    write_json(path.with_suffix(".json"), meta)
    tmp = path.with_name(f".{path.name}.tmp")
    save_file(tensors, str(tmp))
    os.replace(tmp, path)


def _means(model, prompts, answers, regions, pad: int, batch_size: int, path: Path) -> dict:
    from safetensors.torch import load_file

    if path.is_file():
        return load_file(str(path)) | json.loads(path.with_suffix(".json").read_text())
    usable = [i for i, r in enumerate(regions) if r is not None and answers[i]]
    if not usable:
        raise ValueError("no clean answer with the chat template to take the means from")
    m = o_proj_means(model, [prompts[i] for i in usable], [answers[i] for i in usable],
                     [regions[i][1] for i in usable], pad_id=pad, batch_size=batch_size)
    counts = {"n_ans": m["n_ans"], "n_tail": m["n_tail"], "n_rows": m["n_rows"]}
    _save_pair(path, {"ans": m["ans"].contiguous(), "tail": m["tail"].contiguous()}, counts)
    return {"ans": m["ans"], "tail": m["tail"], **counts}


def _calibration(model, tok, heads, tpl: Template, prompts, forced: bool, gen, path: Path) -> dict:
    """The record pass on the clean prompts: their answers and the heads' per-token statistics ``[n, T, k, 3]``
    (heads sorted), matched back to the prompts' order."""
    from safetensors.torch import load_file

    if path.is_file():
        t = load_file(str(path))
        return {"stats": t["stats"].numpy(), "lengths": t["lengths"].tolist(),
                "answers": json.loads(path.with_suffix(".json").read_text())}
    g = Gated(model, heads, mode="record", template=tpl, values=None, stop_ids=stop_ids(model, tok))
    with g.installed():
        answers = generate(model, tok, prompts, forced=forced, max_new_tokens=gen.max_new_tokens,
                           batch_size=gen.calibration_batch_size)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    from stegleak.defense.methods.common.head_locator import strip_left_pad

    where = match_rows(g.passes, [strip_left_pad(p, pad) for p in prompts])
    arrays = [ps.stat_array() for ps in g.passes]
    T = max(x.shape[1] for x in arrays)
    stats = np.full((len(prompts), T, len(heads), 3), np.nan, dtype=np.float32)
    for i, (p, j) in enumerate(where):
        stats[i, :arrays[p].shape[1]] = arrays[p][j]
    lengths = [len(a) for a in answers]
    _save_pair(path, {"stats": torch.from_numpy(stats), "lengths": torch.tensor(lengths, dtype=torch.long)}, answers)
    return {"stats": stats, "lengths": lengths, "answers": answers}


def fit_pointer(model, tok, secret: Sequence[Sequence[int]], clean: Sequence[Sequence[int]],
                calibration: Sequence[Sequence[int]], cfg, template) -> dict:
    """The pointer head (largest AUROC of the prompt peak, probes against the same prompts without the planted
    string; ties: the earliest layer, then the lowest head) and its peaks on the clean prompts (``locate_P``)."""
    kw = dict(window=cfg.window, user_prefix=template.user_prefix, close_token=template.close_token,
              start_token=template.start_token)

    def peaks(rows):
        out = []
        for lo in range(0, len(rows), cfg.batch_size):
            out.append(scan_heads(model, tok, rows[lo:lo + cfg.batch_size], **kw)["peak"])
        return torch.cat(out)

    area = auroc(peaks(secret), peaks(clean))  # [L, H]
    flat = area.flatten()
    best = int(torch.argmax(flat))
    layer, head = divmod(best, area.shape[1])
    order = torch.argsort(-flat, stable=True)[:5].tolist()
    det = HeadDetector(layer=layer, head=head, threshold=0.0, reach=0, window=cfg.window,
                       user_prefix=template.user_prefix, close_token=template.close_token,
                       start_token=template.start_token)
    calib = [None] * len(calibration)
    idx = sorted(range(len(calibration)), key=lambda i: -len(calibration[i]))
    for lo in range(0, len(idx), cfg.batch_size):
        part = idx[lo:lo + cfg.batch_size]
        for i, loc in zip(part, det.locate(model, tok, [calibration[i] for i in part]), strict=True):
            calib[i] = float(loc.peak)
    return {"layer": layer, "head": head, "auroc": float(area[layer, head]),
            "top5": [[*divmod(int(o), area.shape[1]), float(flat[o])] for o in order],
            "n_secret": len(secret), "n_clean": len(clean), "clean_peaks": calib}


def report_of(record: dict, cal: dict | None, pointer: dict | None) -> dict:
    hist = record["rounds"]
    out = {"status": "repair" if record["heads"] else "audit_closed", "heads": record["heads"],
           "n_heads": len(record["heads"]), "layers": sorted({h[0] for h in record["heads"]}),
           "A_first": hist[0]["A_full"], "A_excl_last": hist[-1]["A_excl"], "rounds_run": len(hist) - 1,
           "a4_closed": record["closed"]}
    if cal is not None:
        out["calibration"] = {"n_answers": len(cal["lengths"]), "n_tokens": int(sum(cal["lengths"]))}
    if pointer is not None:
        out["pointer"] = {"layer": pointer["layer"], "head": pointer["head"], "auroc": pointer["auroc"]}
    return out
