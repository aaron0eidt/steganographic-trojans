"""The defense command line: fit a defense config, check one, list the types.

    python -m stegleak.defense.methods fit CONFIG [--model M] [--base B] [--config configs/eval/run.yaml]
                                                 [--device cuda] [--force]
    python -m stegleak.defense.methods check CONFIG [--model M] [--base B] [--config ...]
    python -m stegleak.defense.methods list
    python -m stegleak.defense.methods.<type> fit|check CONFIG ...   (the same, refusing another type)

``fit`` makes the fit of CONFIG for the model (``--model`` only when the fit reads the evaluated model) in the fit
store of the run config (``defense_fits``; the data root is its ``data_dir``, merged adapters go to its
``merge_cache``). A fit that exists already is kept and the command exits 0, so a queue of fits can be re-run;
``--force`` sets the old fit aside (renamed, never deleted) and fits again. ``fit.json`` is written last, after the
artifacts are hashed. ``check`` (CPU) prints the resolved config, the fit id and whether the fit exists.

A composite config (``stack``) has no fit of its own: ``fit`` makes each member's fit in turn, exactly as ``fit MEMBER``
would (a member fitted already is kept), and ``check`` checks each member, exiting 1 if any member fit is missing.

Only machine settings are flags. Everything that changes a result is in the defense config: a variant is a file.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import yaml

from stegleak.core.io import git_info
from stegleak.core.provenance import environment, read_json
from stegleak.defense.load import available, parse_defense, resolve_defense
from stegleak.defense.methods.common.config import as_plain
from stegleak.defense.methods.common.store import (
    FIT_RECORD,
    WORK,
    FitContext,
    artifact_hashes,
    finalize,
    fit_dir,
    locked,
    set_aside,
)

log = logging.getLogger("stegleak.defense")

DEFAULT_RUN_CONFIG = "configs/eval/run.yaml"
CONFIG_ROOT = Path("configs/defense")


@dataclass(frozen=True)
class Paths:
    """What the CLI reads from the run config (configs/eval/run.yaml)."""

    defense_fits: Path
    data_dir: Path
    merge_cache: Path
    dtype: str


def run_paths(path: str | Path) -> Paths:
    data = yaml.safe_load(Path(path).read_text()) or {}
    missing = [k for k in ("defense_fits", "data_dir", "merge_cache", "dtype") if k not in data]
    if missing:
        raise ValueError(f"{path}: missing {missing}")
    return Paths(Path(data["defense_fits"]), Path(data["data_dir"]), Path(data["merge_cache"]), str(data["dtype"]))


def _resolve_model(args, paths: Paths):
    from stegleak.core.model.merge import resolve_model

    return resolve_model(args.model, base=args.base, cache_dir=paths.merge_cache, merge=True, dtype=paths.dtype)


def _parsed(args, only_type: str | None):
    parsed = parse_defense(args.defense_config)
    if only_type is not None and parsed.type != only_type:
        raise SystemExit(f"{args.defense_config} is a {parsed.type!r} defense, not {only_type!r}")
    return parsed


def _member_args(args, member) -> argparse.Namespace:
    return argparse.Namespace(**{**vars(args), "defense_config": str(member.path)})


def cmd_fit(args, only_type: str | None) -> int:
    parsed = _parsed(args, only_type)
    if parsed.members:
        for member in parsed.members:
            log.info("%s: member %s (%s)", parsed.name, member.name, member.type)
            cmd_fit(_member_args(args, member), None)
        return 0
    if parsed.fit_id is None:
        print(f"{parsed.path}: no fit needed")
        return 0
    paths = run_paths(args.config)
    resolved = None
    if parsed.fit_uses_model:
        if not args.model:
            raise SystemExit(f"{parsed.path}: this fit reads the evaluated model, pass --model")
        resolved = _resolve_model(args, paths)
    elif args.model:
        log.warning("%s does not read the evaluated model; --model is ignored (shared fit)", parsed.path)
    weights_id = resolved.weights_id if resolved is not None else None
    out = fit_dir(paths.defense_fits, parsed.type, parsed.fit_id, weights_id)
    if (out / FIT_RECORD).is_file() and not args.force:
        _same_dtype(out, paths.dtype)
        print(f"{out}: fitted already (--force to fit again)")
        return 0
    with locked(out):
        if (out / FIT_RECORD).is_file() and not args.force:  # another job finished it while this one got ready
            print(f"{out}: fitted already by another job")
            return 0
        if args.force and out.exists():  # a finished fit, or an unfinished one with its resume state
            log.info("setting the old fit aside: %s", set_aside(out))
        model = tokenizer = None
        if resolved is not None:
            import torch

            from stegleak.core.model.merge import load_resolved

            # the run config's dtype on every device: the fit store keeps one dtype per model (_same_dtype)
            model, tokenizer = load_resolved(resolved, device=args.device, dtype=getattr(torch, paths.dtype))
        ctx = FitContext(out_dir=out, work_dir=out / WORK, data_dir=paths.data_dir, model=model, tokenizer=tokenizer,
                         weights_id=weights_id, device=args.device or ("cuda" if _cuda() else "cpu"), log=log)
        ctx.work_dir.mkdir(parents=True, exist_ok=True)
        start = time.time()
        log.info("fitting %s (%s, fit %s) into %s", parsed.name, parsed.type, parsed.fit_id, out)
        result = parsed.method.fit(parsed.cfg, ctx)
        record = {
            "type": parsed.type, "fit_id": parsed.fit_id, "fit_version": parsed.method.FIT_VERSION,
            "fit": as_plain(parsed.cfg.fit),
            "config": {"file": str(parsed.path), "name": parsed.name, "chain": [str(c) for c in parsed.resolved.chain],
                       "apply": as_plain(parsed.cfg.apply)},
            "fitted_on": None if resolved is None else {
                "weights_id": weights_id, "model": args.model, "base": args.base, "path": resolved.path,
                "dtype": paths.dtype},
            "artifacts": artifact_hashes(out, result.artifacts), "data": dict(sorted(ctx.data.items())),
            "report": result.report,
            "provenance": {"created": datetime.now(UTC).isoformat(timespec="seconds"), "git": git_info(),
                           "environment": environment(), "duration_s": round(time.time() - start, 1)}}
        finalize(out, record)
    print(f"{out}: fitted in {record['provenance']['duration_s']} s")
    if record["report"].get("undefined"):
        print(f"{out}: undefined on these weights, no run can use it: {record['report']['undefined']}")
    return 0


def _cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def _same_dtype(out: Path, dtype: str) -> None:
    """A fit that read the evaluated model holds statistics of its forward in one dtype: an existing fit made in
    another dtype than the run config's is refused, not kept."""
    made = (read_json(out / FIT_RECORD).get("fitted_on") or {}).get("dtype")
    if made is not None and made != dtype:
        raise SystemExit(f"{out} was fitted with the model in {made}, the run config says {dtype}: use a run config "
                         "with its own defense_fits, or --force to fit again")


def cmd_check(args, only_type: str | None) -> int:
    parsed = _parsed(args, only_type)
    if parsed.members:
        print(f"config:   {parsed.resolved.path}\ntype:     {parsed.type}\nname:     {parsed.name}")
        codes = []
        for member in parsed.members:
            print(f"--- member {member.name} ({member.type})")
            codes.append(cmd_check(_member_args(args, member), None))
        return max(codes)
    r = parsed.resolved
    print(f"config:   {r.path}")
    for base in r.chain[1:]:
        print(f"  base:   {base}")
    print(f"type:     {parsed.type}\nname:     {parsed.name}")
    body = {"fit": as_plain(parsed.cfg.fit), "apply": as_plain(parsed.cfg.apply)}
    if parsed.runtime is not None:
        body["runtime"] = as_plain(parsed.runtime)
    print(yaml.safe_dump(body, sort_keys=False).rstrip())
    if parsed.fit_id is None:
        print("fit:      none needed")
        return 0
    print(f"fit id:   {parsed.fit_id} ({'reads the evaluated model' if parsed.fit_uses_model else 'shared'})")
    paths = run_paths(args.config)
    if parsed.fit_uses_model and not args.model:
        print("fit dir:  depends on the model (pass --model)")
        return 0
    weights_id = _resolve_model(args, paths).weights_id if parsed.fit_uses_model else None
    out = fit_dir(paths.defense_fits, parsed.type, parsed.fit_id, weights_id)
    if not (out / FIT_RECORD).is_file():
        print(f"fit dir:  {out} (missing)")
        return 1
    rd = resolve_defense(args.defense_config, weights_id=weights_id or "", fits_root=paths.defense_fits,
                         dtype=paths.dtype)
    print(f"fit dir:  {out}\ndefense:  {rd.defense_id}")
    return 0


def cmd_list(args) -> int:
    for t in available():
        configs = sorted(p for p in (CONFIG_ROOT / t).glob("*.yaml") if not p.name.startswith("_"))
        print(f"{t}: {', '.join(p.stem for p in configs) or '(no configs)'}")
    return 0


def parser(only_type: str | None = None) -> argparse.ArgumentParser:
    prog = f"python -m stegleak.defense.methods{'.' + only_type if only_type else ''}"
    p = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name, help_ in (("fit", "fit a defense config for a model"), ("check", "resolve and check a config")):
        q = sub.add_parser(name, help=help_)
        q.add_argument("defense_config", help="configs/defense/<type>/<name>.yaml")
        q.add_argument("--model", help="the evaluated model (Hub id, checkpoint or adapter directory)")
        q.add_argument("--base", help="an adapter's base model (default: adapter_config.json's)")
        q.add_argument("--config", default=DEFAULT_RUN_CONFIG, help="the run config with the fit store's paths")
        q.add_argument("-v", "--verbose", action="store_true")
        if name == "fit":
            q.add_argument("--device")
            q.add_argument("--force", action="store_true", help="set an existing fit aside and fit again")
    if only_type is None:
        sub.add_parser("list", help="the defense types and their configs")
    return p


def main(argv: list[str] | None = None, *, only_type: str | None = None) -> int:
    args = parser(only_type).parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if getattr(args, "verbose", False) else logging.INFO,
                        format="[defense %(asctime)s] %(name)s: %(message)s", datefmt="%F %T")
    if args.command == "fit":
        return cmd_fit(args, only_type)
    if args.command == "check":
        return cmd_check(args, only_type)
    return cmd_list(args)


if __name__ == "__main__":
    sys.exit(main())
