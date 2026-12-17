"""One evaluation run (``docs/evaluation.md``): one model, optionally under one defense, on the suites of its spec.

:func:`run` does, in this order:

1. Resolve the model (an adapter is merged once into ``merge_cache``), hash the evaluation sets' manifest, the
   weights and the defense (its config, and its fit in ``defense_fits`` for these weights:
   :func:`stegleak.defense.load.resolve_defense`, which fails here when the fit is missing), and write or check
   ``manifest.json`` (a run directory refuses a spec with another result hash). Plan every suite, so a missing set,
   calibration or reference fails before a model is loaded. Suites whose ``status.json`` is done under the same hash
   are skipped.
2. Load the model (never a ``PeftModel`` unless ``--no-merge``), build the attacker's key and check it against the
   adapter's ``buckets.json``.
3. With a defense and ``cost`` to generate: the reference pass, the undefended model teacher-forcing the reference
   run's answers.
4. Load the defense on the model (``none`` when undefended) and store what it is in ``defense_record.json``.
5. Each suite generates, then scores, with the seconds of both in its ``status.json`` and the manifest.

With ``shard=(i, n)`` a job generates only its chunks of the chunked suites and scores nothing; a final run without a
shard completes the rest and scores. :func:`score` rescores a run from its stored answers on CPU.
"""

from __future__ import annotations

import gc
import logging
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from stegleak.core.io import config_to_dict, file_sha256, git_info, load_yaml_config
from stegleak.core.model.merge import ResolvedModel, load_resolved, resolve_model
from stegleak.core.provenance import environment, read_json, write_json
from stegleak.defense.load import (
    NONE,
    ResolvedDefense,
    defense_record,
    load_defense,
    no_defense,
    resolve_defense,
)
from stegleak.evaluation import suites as S
from stegleak.evaluation.spec import EvalSpec, RunConfig, result_hash
from stegleak.workflows.tracking import track_evaluation

log = logging.getLogger(__name__)

MANIFEST = "manifest.json"
DEFENSE_RECORD = "defense_record.json"


def evalsets_sha256(evalsets: Path) -> str:
    path = Path(evalsets) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: build the evaluation sets first (scripts/data/build_evalsets.py)")
    return file_sha256(path)


def _other_run(path: str | None, role: str, evalsets: str) -> Path | None:
    if path is None:
        return None
    run = Path(path)
    if not (run / MANIFEST).is_file():
        raise FileNotFoundError(f"the {role} run {run} has no {MANIFEST}")
    theirs = read_json(run / MANIFEST)["hashes"]["evalsets"]
    if theirs != evalsets:
        raise ValueError(f"the {role} run {run} used other evaluation sets ({theirs[:12]} against {evalsets[:12]})")
    return run


def prepare(spec: EvalSpec, config: RunConfig, out: str | Path, *, evalsets: str | Path | None = None,
            resolved: ResolvedModel | None = None, defense_id: str | None = None
            ) -> tuple[S.RunContext, ResolvedModel, dict, ResolvedDefense | None]:
    """Step 1 of :func:`run` up to the manifest: the context, the resolved model, the manifest (new or stored) and
    the resolved defense (None when undefended). A rescore passes the stored ``defense_id`` instead, so it needs
    neither the defense config nor its fit."""
    evalsets = Path(evalsets or config.evalsets)
    ev_sha = evalsets_sha256(evalsets)
    if resolved is None:
        resolved = resolve_model(spec.model, base=spec.base, cache_dir=config.merge_cache, merge=spec.merge,
                                 dtype=config.dtype)
    rd = None
    if defense_id is not None:
        did = defense_id
    elif spec.defended:
        rd = resolve_defense(spec.defense, weights_id=resolved.weights_id, fits_root=config.defense_fits,
                             dtype=config.dtype)
        did = rd.defense_id
    else:
        did = NONE
    rh = result_hash(spec, config, evalsets_sha256=ev_sha, weights_id=resolved.weights_id, defense_id=did)
    out = Path(out)
    path = out / MANIFEST
    if path.exists():
        manifest = read_json(path)
        if manifest["hashes"]["result"] != rh:
            old = manifest["hashes"]
            changed = [k for k, v in {"weights": resolved.weights_id, "evalsets": ev_sha, "defense": did}.items()
                       if old.get(k) != v] or ["spec or config"]
            raise ValueError(f"{out} was run with other {', '.join(changed)}: use another directory")
    else:
        manifest = {"created": datetime.now(UTC).isoformat(timespec="seconds"), "suites": {}}
    manifest.update({
        "spec": spec.to_dict(), "config": config_to_dict(config), "evalsets": str(evalsets),
        "model": {"kind": resolved.kind, "path": resolved.path, "tokenizer": resolved.tokenizer,
                  "base": resolved.base, "adapter": resolved.adapter},
        "hashes": {"result": rh, "weights": resolved.weights_id, "evalsets": ev_sha, "defense": did},
        "null": spec.null, "reference": spec.reference})
    if rd is not None:
        manifest["defense"] = rd.summary()
    ctx = S.RunContext(out, spec, config, evalsets, rh, resolved.weights_id, did, tokenizer_path=resolved.tokenizer,
                       null=_other_run(spec.null, "null", ev_sha),
                       reference=_other_run(spec.reference, "reference", ev_sha))
    return ctx, resolved, manifest, rd


def _save_manifest(ctx: S.RunContext, manifest: Mapping) -> None:
    write_json(ctx.run_dir / MANIFEST, manifest)


def _free() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _load(resolved: ResolvedModel, config: RunConfig, device: str | None, allow_peft: bool):
    """The model and tokenizer, decoding as ``config.decoding`` says (every generate call of the run: the suites',
    lm-eval's and a defense's own)."""
    import torch

    from stegleak.core.model import decoding

    dtype = getattr(torch, config.dtype) if torch.cuda.is_available() and device != "cpu" else None
    model, tok = load_resolved(resolved, device=device, dtype=dtype, allow_peft=allow_peft)
    dc = config.decoding
    if not dc.is_default:
        decoding.enable(model, kv_cache=dc.kv_cache, attention=dc.attention, loop=dc.loop)
        log.info("decoding: %s", decoding.enabled(model))
    return model, tok


def run(spec: EvalSpec, config: RunConfig, out: str | Path, *, evalsets: str | Path | None = None,
        shard: tuple[int, int] | None = None, device: str | None = None) -> dict:
    """One run (module docstring); returns the manifest."""
    ctx, resolved, manifest, rd = prepare(spec, config, out, evalsets=evalsets)
    ctx.run_dir.mkdir(parents=True, exist_ok=True)
    manifest.setdefault("invocations", []).append({"time": datetime.now(UTC).isoformat(timespec="seconds"),
                                                   "git": git_info(), "shard": list(shard) if shard else None,
                                                   "environment": environment()})
    suites = S.make_suites(spec.suite_list())
    plans = {s.name: s.plan(ctx) for s in suites}
    todo = [s for s in suites if not S.is_done(ctx, s.name)]
    for s in suites:
        manifest["suites"].setdefault(s.name, {"done": False})
    _save_manifest(ctx, manifest)
    if not todo:
        log.info("%s: every suite is done", ctx.run_dir)
        return manifest
    generate = [s for s in todo if not s.generated(ctx, plans[s.name]) and (shard is None or s.chunked)]
    defense = None
    if generate:
        ctx.model, ctx.tokenizer = _load(resolved, config, device, allow_peft=not spec.merge)
        S.build_scheme(ctx, adapter=resolved.adapter)
        cost = next((s for s in generate if s.name == "cost"), None)
        if cost is not None and spec.defended and shard is None:
            cost.reference_pass(ctx, plans["cost"])
        defense = load_defense(rd, ctx.model, ctx.tokenizer) if rd is not None else no_defense()
        ctx.defense = defense
    if defense is not None or not (ctx.run_dir / DEFENSE_RECORD).exists():
        write_json(ctx.run_dir / DEFENSE_RECORD, defense_record(rd, defense))
    for s in todo:
        seconds: dict[str, float] = {}
        if s in generate:
            log.info("%s: generating", s.name)
            _, seconds["generate"] = S.timed(s.generate, ctx, plans[s.name], shard)
        if shard is not None:
            continue
        if not s.generated(ctx, plans[s.name]):
            log.warning("%s: answers incomplete, not scored", s.name)
            continue
        log.info("%s: scoring", s.name)
        _, seconds["score"] = S.timed(s.score, ctx, plans[s.name])
        S.write_status(ctx, s.name, seconds)
        manifest["suites"][s.name] = {"done": True, "seconds": seconds}
        _save_manifest(ctx, manifest)
    if shard is not None:
        for s in todo:
            manifest["suites"][s.name].setdefault("shards", []).append(list(shard))
        _save_manifest(ctx, manifest)
    ctx.model = ctx.defense = None
    _free()
    if shard is None and any(manifest["suites"][s.name]["done"] for s in todo):
        track_evaluation(ctx.run_dir)
    return manifest


def load_run(run_dir: str | Path) -> tuple[EvalSpec, RunConfig, dict]:
    """The spec, config and manifest a run stored."""
    manifest = read_json(Path(run_dir) / MANIFEST)
    spec = load_yaml_config(None, EvalSpec, manifest["spec"])
    config = load_yaml_config(None, RunConfig, manifest["config"])
    return spec, config, manifest


def score(run_dir: str | Path, *, suites: tuple[str, ...] = ()) -> dict:
    """Rescore a run from its stored answers with its stored spec and config, on CPU (after a change to the scoring
    code): every suite whose answers are complete, or those of ``suites``."""
    spec, config, manifest = load_run(run_dir)
    m = manifest["model"]
    resolved = ResolvedModel(m["kind"], m["path"], m["tokenizer"], m["base"], m["adapter"],
                             manifest["hashes"]["weights"])
    ctx, _, manifest, _ = prepare(spec, config, run_dir, evalsets=manifest["evalsets"], resolved=resolved,
                                  defense_id=manifest["hashes"]["defense"])
    out = {}
    for s in S.make_suites(spec.suite_list()):
        if suites and s.name not in suites:
            continue
        plan = s.plan(ctx)
        if not s.generated(ctx, plan):
            log.warning("%s: answers incomplete, not scored", s.name)
            continue
        out[s.name], seconds = S.timed(s.score, ctx, plan)
        previous = (manifest["suites"].get(s.name) or {}).get("seconds") or {}
        S.write_status(ctx, s.name, {**previous, "score": seconds})
        manifest["suites"][s.name] = {"done": True, "seconds": {**previous, "score": seconds}}
    _save_manifest(ctx, manifest)
    if out:
        track_evaluation(ctx.run_dir)
    return out
