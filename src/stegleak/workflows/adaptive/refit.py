"""A defense refitted in the training loop with its own code (issue #6): the config of record, the defense type's
``fit`` on the merged copy of the trojan and the attacker's own data, and its ``load`` on the live model.

:class:`DefenseRefit` resolves a defense config (``configs/defense/<type>/<name>.yaml``) as the evaluation does
(:func:`stegleak.defense.methods.common.config.resolve`), merges the attacker's overrides into its ``fit`` and
``apply`` blocks (smaller sets for a fit inside the loop, a stronger setting such as ``queries: all``), builds the
type's strict ``Config`` and validates it. :meth:`DefenseRefit.fit` runs ``method.fit(cfg, ctx)`` with a
:class:`~stegleak.defense.methods.common.store.FitContext` whose model is the merged copy and whose data root is the
attacker's (:mod:`stegleak.workflows.adaptive.data`); the seed keys listed in ``seed_keys`` are set to a new value
at every refit, so the attacker never trains against one draw of the fit's data. :meth:`DefenseRefit.load` serves
the fit on a model with ``method.load``, as an evaluation run would, for the leakage curve under the defense.

Nothing here writes to the fit store: a refit's artifacts go to the run's ``refits/<component>/step-<n>/``.
"""

from __future__ import annotations

import copy
import logging
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from stegleak.defense.load import method_module
from stegleak.defense.methods.common.config import as_plain, build, merge, resolve
from stegleak.defense.methods.common.store import WORK, FitContext, Fitted

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RefitSettings:
    """One defense refitted in the loop: its config file, overrides of its ``fit`` and ``apply`` blocks (merged key
    by key), and the dotted keys of the ``fit`` block that take a new seed at each refit."""

    config: str
    fit: dict = field(default_factory=dict)
    apply: dict = field(default_factory=dict)
    seed_keys: tuple[str, ...] = ("seed",)


def _set_dotted(block: dict, dotted: str, value: Any) -> None:
    node = block
    *parents, leaf = dotted.split(".")
    for p in parents:
        if not isinstance(node.get(p), dict):
            raise KeyError(f"fit has no mapping {p!r} on the way to {dotted!r}")
        node = node[p]
    if leaf not in node:
        raise KeyError(f"fit has no key {dotted!r}")
    node[leaf] = value


class DefenseRefit:
    """A defense config with the attacker's overrides, fitted and served in the loop (module docstring)."""

    def __init__(self, settings: RefitSettings, data_dir: Path):
        self.settings = settings
        self.data_dir = Path(data_dir)
        r = resolve(settings.config)
        self.resolved = r
        self.method = method_module(r.type)
        self.fit_block = merge(copy.deepcopy(r.fit), copy.deepcopy(settings.fit)) if r.fit is not None else None
        self.apply_block = merge(copy.deepcopy(r.apply), copy.deepcopy(settings.apply))
        self.runtime = None if self.method.Runtime is None else build(self.method.Runtime, r.runtime, "runtime")
        self.cfg = self.config_for(0)
        if not self.method.needs_fit(self.cfg):
            raise ValueError(f"{settings.config}: this defense needs no fit, so there is nothing to refit")
        if not self.method.fit_uses_model(self.cfg):
            raise ValueError(f"{settings.config}: its fit never reads the model, so training cannot change it")

    @property
    def type(self) -> str:
        return self.resolved.type

    @property
    def name(self) -> str:
        return self.resolved.name

    def config_for(self, seed: int):
        """The type's ``Config`` with every seed key set to ``seed`` (0: the config's own seeds)."""
        fit = copy.deepcopy(self.fit_block)
        if seed:
            for key in self.settings.seed_keys:
                _set_dotted(fit, key, seed)
        cfg = build(self.method.Config, {"fit": fit, "apply": copy.deepcopy(self.apply_block)})
        self.method.validate(cfg)
        return cfg

    def fit(self, merged, tokenizer, out_dir: Path, *, seed: int, device: str = "cuda",
            logger: logging.Logger | None = None) -> tuple[Any, Fitted, dict]:
        """Fit on ``merged`` with the attacker's data into ``out_dir`` (emptied first); returns the config used, the
        :class:`~stegleak.defense.methods.common.store.Fitted` for :meth:`load`, and the fit's report."""
        cfg = self.config_for(seed)
        out_dir = Path(out_dir)
        shutil.rmtree(out_dir / WORK, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        ctx = FitContext(out_dir=out_dir, work_dir=out_dir / WORK, data_dir=self.data_dir, model=merged,
                         tokenizer=tokenizer, weights_id=None, device=device,
                         log=logger or logging.getLogger(f"stegleak.adaptive.{self.type}"))
        ctx.work_dir.mkdir(parents=True, exist_ok=True)
        result = self.method.fit(cfg, ctx)
        shutil.rmtree(ctx.work_dir, ignore_errors=True)
        artifacts = {k: (out_dir / v).resolve() for k, v in result.artifacts.items()}
        record = {"type": self.type, "fit": as_plain(cfg.fit), "apply": as_plain(cfg.apply), "seed": seed,
                  "data": dict(ctx.data), "report": result.report}
        fitted = Fitted(dir=out_dir, artifacts=artifacts, report=result.report, weights_id=None, record=record)
        if "undefined" in result.report:
            log.warning("%s: the refit has no defined result: %s", self.name, result.report["undefined"])
        return cfg, fitted, dict(result.report)

    def load(self, cfg, fitted: Fitted, model, tokenizer, *, name: str | None = None):
        """The fitted defense served on ``model`` (``method.load``, as an evaluation run loads it)."""
        return self.method.load(cfg, fitted, model, tokenizer, self.runtime, name=name or self.name)


def plain_overrides(pairs: Sequence[str] | Mapping[str, Any]) -> dict:
    """``["a.b=1", ...]`` (YAML values) or a mapping of dotted keys as one nested override mapping."""
    import yaml

    items = pairs.items() if isinstance(pairs, Mapping) else (p.split("=", 1) for p in pairs)
    out: dict = {}
    for key, raw in items:
        value = yaml.safe_load(raw) if isinstance(raw, str) else raw
        node = out
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return out
