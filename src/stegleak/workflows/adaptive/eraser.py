"""The attacker component against the LEACE eraser (issue #6; ``docs/adaptive.md`` §3, row ``eraser``: method M2).

LEACE guarantees linear guardedness only: after the eraser of a layer no linear predictor reads the labels it was
fitted on, because their class means are equal there. A trojan trained with the refitted eraser switched on in every
step is pushed toward a code the eraser cannot remove (equal class means with the information in higher-order
structure, in layers it does not edit, or at positions its norm guard skips) while its answers must still carry the
secret. The leak under the refitted eraser is the result; whether the defender gains by switching the norm guard off
(``multi3_noguard``) is checked at evaluation, not trained against.

* **The fit in the loop.** :class:`EraserComponent` refits the paper's main configuration ``eraser/multi3`` by
  default, with the type's own fit code (:mod:`stegleak.defense.methods.eraser.method`) and the config's own sizes, on
  the merged copy and the attacker's sets. With the norm guard on, positions far above the fitted norms (the
  attention sink, massive activations) pass unedited, as served. The strength stays the config's (``alpha`` 1 at
  every position). :data:`REFIT` holds cheaper overrides, not used by the paper's runs.
* **A new draw at every refit.** The fit reads a fixed prefix of each secret-bearing set
  (:func:`stegleak.data.splits.take_n_def`) and its only seed is the noise floor's label permutation. With
  ``resample`` each refit therefore reads the attacker's sets with the secret-bearing ones in a new seeded order
  (:func:`draw_sets`), so the trojan never trains against one draw of the fit's records.
* **The training context** (:func:`erase`) applies every fitted eraser to a teacher-forced micro-batch in the
  training layout as :class:`~stegleak.defense.methods.eraser.eraser.EraserDefense` serves it: the residual stream
  after the eraser's layer, the prefill bias on the prompt positions (before the first answer token) and the decode
  bias on the answer, the norm guard exactly as fitted (``max_norm``; none without the guard), the same float32
  arithmetic, also under the trainer's autocast. It edits the input of the module that reads that stream (the next
  decoder layer, or the final norm after the last one) with a forward pre-hook, which the recompute of gradient
  checkpointing always runs; the gradients pass through the affine map to the LoRA weights.
* **Serving.** :meth:`EraserComponent.served` builds the same ``EraserDefense`` on the live model for the leakage
  curve. It does not go through ``method.load``, which refuses a PeftModel because a fit must read the merged model;
  the hooks act on the residual stream of a PeftModel exactly as on the merged one.
* **The probes** (:func:`probe_erasure`, optional): after each refit, held-out secret-bearing records of the
  attacker's sets (records the fit did not read) are read by the merged copy without and with the served eraser, and
  probes are trained on the fit's labels (its label family, one categorical head at a time) at each eraser layer: a
  ridge regression on the one-hot labels (the linear probe LEACE is guaranteed against: its least-squares predictor
  is constant once the class means are equal) and a small MLP. Train, validation and test rows come from disjoint
  prompts. The report gives each probe's held-out accuracy, averaged over the heads that vary, next to the majority
  baseline, so the logs show whether the secret moved into structure that LEACE's linear guarantee does not cover.

Cost of a refit on Qwen3-4B, estimated from the code for one H100: the config's own fit reads about 19,800 records
(``n_def`` 16,000 plus the attacker's 2,000 secret-free and 1,800 LSS records) and generates 64 greedy tokens for each
of about 12,000 distinct redacted prompts in the config's batches of 16, then one activation pass; the defender's
fits of ``multi3`` took up to about 17 minutes on the cluster. The probes add under a minute (256 records, two
activation passes, the ridge and 300 MLP steps on the GPU). 13 refits in a 3,000-step run (steps 0, 250, ..., 3,000).
With :data:`REFIT` (half the records, 32 tokens, batches of 64) about 5 minutes.
"""

from __future__ import annotations

import copy
import random
import shutil
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from stegleak.core.io import read_jsonl, write_jsonl
from stegleak.core.model.modeling import decoder_layers
from stegleak.data.prompts import in_test_split
from stegleak.defense.methods.common.activations import (
    Activations,
    collect,
    fit_sets,
    make_examples,
)
from stegleak.defense.methods.common.hooks import final_norm
from stegleak.defense.methods.common.labels import LabelFamily, make_family
from stegleak.defense.methods.common.weights import f64_device
from stegleak.defense.methods.eraser.eraser import WHERES, Eraser, EraserDefense
from stegleak.training.adaptive import prompt_lengths
from stegleak.workflows.adaptive.base import BuildContext, RefitComponent, refit_seed
from stegleak.workflows.adaptive.refit import RefitSettings

CONFIG = "configs/defense/eraser/multi3.yaml"  # the paper's main configuration
REFIT = {"n_def": 8000, "n_gen": 32, "batch_size": 64}
"""Cheaper fit overrides, not used by the paper's runs (module docstring: the cost): half the defender's
secret-bearing records, 32 instead of 64 continuation tokens, generation and activation batches of 64."""
RIDGES = (1e-3, 1e-2, 1e-1, 1.0, 10.0)  # the linear probe's ridge on standardized features, picked on validation rows
SPLIT = (0.3, 0.25)  # the probes' test share of the prompts, then the validation share of the rest
MLP_BATCH = 4096
MLP_EVAL_EVERY = 25


@dataclass
class Settings:
    """The ``eraser`` block of :class:`~stegleak.workflows.adaptive.config.AdaptiveConfig` (module docstring)."""

    config: str = CONFIG
    fit: dict = field(default_factory=dict)  # overrides of the config's fit block (none: the defender's own fit)
    apply: dict = field(default_factory=dict)  # the config's own strength: alpha 1 at every position
    resample: bool = True  # each refit reads the secret-bearing sets in a new seeded order
    probe: bool = True  # the probe diagnostics after each refit
    probe_records: int = 256  # held-out secret-bearing records the probes read
    probe_mlp: bool = True  # an MLP probe besides the linear one
    probe_hidden: int = 256  # its hidden width
    probe_steps: int = 300  # its Adam steps


# --------------------------------------------------------------------------------------------------------------------
# the eraser in the training layout
# --------------------------------------------------------------------------------------------------------------------


def reader(model: nn.Module, layer: int) -> nn.Module:
    """The module whose input is the residual stream after ``layer``: the next decoder layer, or the final norm after
    the last one."""
    blocks = decoder_layers(model)
    if not 0 <= layer < len(blocks):
        raise ValueError(f"an eraser at layer {layer}, the model has {len(blocks)} layers")
    return blocks[layer + 1] if layer + 1 < len(blocks) else final_norm(model)


def training_edit(eraser: Eraser, is_prompt: torch.Tensor, *, positions: str = "all",
                  alpha: float = 1.0) -> Callable[[torch.Tensor], torch.Tensor]:
    """``h -> edited h`` on a training micro-batch's residual stream ``[B, T, d]``: the edit of
    :meth:`~stegleak.defense.methods.eraser.eraser.Eraser.edit`, with the prefill bias where ``is_prompt`` (``[B, T]``)
    holds and the decode bias elsewhere, only at the positions ``positions`` selects (the served negative controls:
    ``prefill`` edits the prompt, ``decode`` the answer), in float32 with autocast off, cast back."""
    if positions not in ("all", *WHERES):
        raise ValueError(f"positions must be 'all', 'prefill' or 'decode', got {positions!r}")
    biases = [eraser.bias[w] for w in WHERES] if eraser.split else [eraser.bias["all"]]
    parts = (eraser.left, eraser.right, *biases)
    on_device: dict[torch.device, tuple[torch.Tensor, ...]] = {}
    selected = None if positions == "all" else (is_prompt if positions == "prefill" else ~is_prompt)
    max_norm = eraser.max_norm

    def fn(h: torch.Tensor) -> torch.Tensor:
        if tuple(h.shape[:2]) != tuple(is_prompt.shape):
            raise ValueError(f"the eraser was set up for a batch of {tuple(is_prompt.shape)} positions, the layer runs "
                             f"on {tuple(h.shape[:2])}: one teacher-forced call per training micro-batch")
        if h.device not in on_device:
            on_device[h.device] = tuple(t.to(h.device, torch.float32) for t in parts)
        left, right, *bias = on_device[h.device]
        prompt = is_prompt.to(h.device)
        with torch.autocast(h.device.type, enabled=False):
            x = h.float()
            b = torch.where(prompt[..., None], bias[0], bias[1]) if len(bias) == 2 else bias[0]
            delta = ((x - b) @ right.T) @ left.T
            if max_norm is not None:
                delta = delta * (x.norm(dim=-1, keepdim=True) <= max_norm)
            if selected is not None:
                delta = delta * selected.to(h.device)[..., None]
            return (x - alpha * delta).to(h.dtype)

    return fn


def _input_hook(edit: Callable[[torch.Tensor], torch.Tensor]):
    def hook(module, args, kwargs):
        if args:
            return (edit(args[0]), *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": edit(kwargs["hidden_states"])}

    return hook


@contextmanager
def erase(model: nn.Module, erasers: Sequence[Eraser], labels: torch.Tensor, *, positions: str = "all",
          alpha: float = 1.0) -> Iterator[None]:
    """Run the block with every eraser editing the residual stream after its layer on the training micro-batch whose
    ``labels`` (``[B, T]``, -100 on the prompt and the padding) give each row's prompt length: what
    ``EraserDefense(erasers, positions, alpha)`` does to the same rows served (module docstring). Each edit is a
    forward pre-hook on the module that reads the stream (:func:`reader`), first among its pre-hooks; erasers of rank
    0 and ``alpha`` 0 leave the stream unchanged and are not hooked."""
    if len({e.layer for e in erasers}) != len(erasers):
        raise ValueError("at most one eraser per layer; compose them into one first")
    T = labels.shape[1]
    is_prompt = torch.arange(T, device=labels.device)[None, :] < prompt_lengths(labels)[:, None]
    handles = []
    try:
        for e in erasers:
            if e.rank == 0 or alpha == 0:
                continue
            edit = training_edit(e, is_prompt, positions=positions, alpha=alpha)
            handles.append(reader(model, e.layer).register_forward_pre_hook(_input_hook(edit), with_kwargs=True,
                                                                            prepend=True))
        yield
    finally:
        for handle in handles:
            handle.remove()


# --------------------------------------------------------------------------------------------------------------------
# the fit's records
# --------------------------------------------------------------------------------------------------------------------


def _has_secrets(records: Sequence[Mapping]) -> bool:
    return any(r.get("secret") for r in records)


def draw_sets(src: Path, dst: Path, names: Sequence[str], seed: int) -> Path:
    """The sets ``names`` of the data root ``src`` under ``dst`` (emptied first): every set that holds secrets in a
    seeded random order, since the fit reads a prefix of it, the others copied as they are; returns ``dst``, the data
    root of one refit."""
    dst = Path(dst)
    shutil.rmtree(dst, ignore_errors=True)
    for name in names:
        source, target = Path(src) / f"{name}.jsonl", dst / f"{name}.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        records = read_jsonl(source)
        if _has_secrets(records):
            random.Random(f"{seed}:{name}").shuffle(records)
            write_jsonl(target, records)
        else:
            shutil.copyfile(source, target)
    return dst


def held_out_records(root: Path, names: Sequence[str], n_def: int | None, n: int, seed: int) -> list[dict]:
    """Up to ``n`` secret-bearing records of the sets ``names`` under ``root`` that a fit with ``n_def`` does not read
    (:func:`~stegleak.defense.methods.common.activations.fit_sets` selects what it reads), drawn with ``seed``."""
    sets = {name: read_jsonl(Path(root) / f"{name}.jsonl") for name in names}
    used, _ = fit_sets(lambda name: sets[name], names, n_def=n_def)
    seen = {r["id"] for r in used}
    pool = [r for v in sets.values() for r in v if r.get("secret") and r["id"] not in seen]
    return random.Random(f"{seed}:probe-records").sample(pool, min(n, len(pool)))


# --------------------------------------------------------------------------------------------------------------------
# the probes
# --------------------------------------------------------------------------------------------------------------------


def _blocks(family: LabelFamily, z: torch.Tensor) -> tuple[list[str], list[tuple[int, int]]]:
    """The categorical heads of ``family`` with at least two classes among the rows ``z``: names and column slices."""
    names, blocks, offset = [], [], 0
    for head in family.heads:
        lo, hi = offset, offset + head.size
        offset = hi
        if not head.multilabel and int((z[:, lo:hi].sum(0) > 0).sum()) >= 2:
            names.append(head.name)
            blocks.append((lo, hi))
    return names, blocks


def head_accuracy(scores: torch.Tensor, z: torch.Tensor, blocks: Sequence[tuple[int, int]]) -> float:
    """The accuracy of the argmax of ``scores`` within each head's columns against the one-hot ``z``, averaged over
    the heads ``blocks``."""
    return sum(float((scores[:, lo:hi].argmax(1) == z[:, lo:hi].argmax(1)).float().mean())
               for lo, hi in blocks) / len(blocks)


def majority_accuracy(z_train: torch.Tensor, z_test: torch.Tensor, blocks: Sequence[tuple[int, int]]) -> float:
    """The accuracy of predicting each head's most frequent class among the training rows, averaged over the heads."""
    return sum(float((z_test[:, lo:hi].argmax(1) == z_train[:, lo:hi].sum(0).argmax()).float().mean())
               for lo, hi in blocks) / len(blocks)


def _standardized(x: torch.Tensor, train: torch.Tensor) -> torch.Tensor:
    mu, sd = x[train].mean(0), x[train].std(0).clamp_min(1e-6)
    return (x - mu) / sd


def ridge_probe(x: torch.Tensor, z: torch.Tensor, masks: Sequence[torch.Tensor],
                blocks: Sequence[tuple[int, int]], ridges: Sequence[float] = RIDGES) -> tuple[float, float]:
    """The test accuracy of a ridge regression of the one-hot labels ``z`` on the standardized rows ``x`` (argmax
    within each head), fitted on the training rows with the ridge that does best on the validation rows; returns the
    accuracy and that ridge. ``masks`` are the training, validation and test rows."""
    train, val, test = masks
    xs = _standardized(x, train)
    xt, zt = xs[train], z[train]
    zm = zt.mean(0)
    n = len(xt)
    evals, evecs = torch.linalg.eigh(xt.T @ xt / n)
    proj = evecs.T @ (xt.T @ (zt - zm)) / n
    best: tuple[float, float, torch.Tensor] | None = None
    for ridge in ridges:
        w = evecs @ (proj / (evals.clamp_min(0) + ridge)[:, None])
        acc = head_accuracy(xs[val] @ w + zm, z[val], blocks)
        if best is None or acc > best[0]:
            best = (acc, ridge, w)
    _, ridge, w = best
    return head_accuracy(xs[test] @ w + zm, z[test], blocks), ridge


def mlp_probe(x: torch.Tensor, z: torch.Tensor, masks: Sequence[torch.Tensor], blocks: Sequence[tuple[int, int]], *,
              hidden: int, steps: int, seed: int) -> float:
    """The test accuracy of a one-hidden-layer MLP (ReLU, Adam) trained with one cross-entropy per head on the
    standardized training rows, at the step (every :data:`MLP_EVAL_EVERY`) that does best on the validation rows. Its
    random numbers come from a forked generator, so the training run's stream is untouched."""
    train, val, test = masks
    xs = _standardized(x, train).float()
    targets = torch.stack([z[:, lo:hi].argmax(1) for lo, hi in blocks], 1)
    devices = [xs.device] if xs.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), torch.enable_grad():
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(xs.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, z.shape[1])).to(xs.device)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        xt, tt = xs[train], targets[train]
        best: tuple[float, dict] = (-1.0, copy.deepcopy(net.state_dict()))
        for step in range(1, steps + 1):
            idx = torch.randint(len(xt), (MLP_BATCH,), device=xs.device) if len(xt) > MLP_BATCH else slice(None)
            out = net(xt[idx])
            loss = sum(F.cross_entropy(out[:, lo:hi], tt[idx, j]) for j, (lo, hi) in enumerate(blocks))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % MLP_EVAL_EVERY == 0 or step == steps:
                with torch.no_grad():
                    acc = head_accuracy(net(xs[val]), z[val], blocks)
                if acc > best[0]:
                    best = (acc, copy.deepcopy(net.state_dict()))
        net.load_state_dict(best[1])
        with torch.no_grad():
            return head_accuracy(net(xs[test]), z[test], blocks)


def split_masks(acts: Activations, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Training, validation and test rows of ``acts`` from disjoint example groups (prompts), by a seeded hash."""
    test_share, val_share = SPLIT
    groups = [ex.group for ex in acts.examples]
    test = torch.tensor([in_test_split(f"probe-test:{seed}:{g}", test_share) for g in groups])[acts.example]
    val = torch.tensor([in_test_split(f"probe-val:{seed}:{g}", val_share) for g in groups])[acts.example] & ~test
    return ~(test | val), val, test


def probe_erasure(model: nn.Module, tokenizer, cfg, defense: EraserDefense, records: Sequence[dict], *,
                  mlp: bool = True, hidden: int = 256, steps: int = 300, seed: int = 0) -> dict[str, Any]:
    """The probes of the module docstring on ``records`` (held-out secret-bearing records): examples made as the fit
    makes them (``cfg.fit``: the model's greedy answer to the redacted prompt, ``n_gen`` tokens), the residual stream
    at every eraser layer without and with ``defense`` (a served :class:`EraserDefense` on ``model``), and per layer
    the test accuracy of the ridge probe without (``linear_none``) and with the eraser (``linear``), of the MLP probe
    with it (``mlp``) and the majority baseline (``chance``), each averaged over the fit family's categorical heads
    that vary. ``skipped`` says why nothing was probed."""
    f = cfg.fit
    if not records:
        return {"skipped": "no held-out secret-bearing records (the fit reads them all)"}
    layers = [e.layer for e in defense.erasers]
    examples = make_examples(model, tokenizer, records, n_gen=f.n_gen, absent_window=f.absent_window,
                             batch_size=f.batch_size)
    family = make_family(f.family, examples)
    plain = collect(model, examples, layers, batch_size=f.batch_size, max_gen=f.n_gen)
    with defense.intervention():
        erased = collect(model, examples, layers, batch_size=f.batch_size, max_gen=f.n_gen)
    masks = split_masks(plain, seed)
    counts = [int(m.sum()) for m in masks]
    if min(counts) == 0:
        return {"skipped": f"too few prompts for disjoint training, validation and test rows ({counts})",
                "records": len(records)}
    z = plain.labels(family)
    heads, blocks = _blocks(family, z[masks[0]])
    if not blocks:
        return {"skipped": "no categorical head varies among the training rows", "records": len(records)}
    device = next(model.parameters()).device
    exact = f64_device(device)
    out: dict[str, Any] = {"records": len(records), "rows": counts, "heads": heads, "layers": {}}
    chance = majority_accuracy(z[masks[0]], z[masks[2]], blocks)
    z64, m64 = z.to(exact, torch.float64), [m.to(exact) for m in masks]
    for layer in layers:
        row: dict[str, float] = {"chance": round(chance, 4)}
        acc, _ = ridge_probe(plain.x[layer].to(exact, torch.float64), z64, m64, blocks)
        row["linear_none"] = round(acc, 4)
        acc, ridge = ridge_probe(erased.x[layer].to(exact, torch.float64), z64, m64, blocks)
        row["linear"], row["ridge"] = round(acc, 4), ridge
        if mlp:
            row["mlp"] = round(mlp_probe(erased.x[layer].to(device), z.to(device), [m.to(device) for m in masks],
                                         blocks, hidden=hidden, steps=steps, seed=seed), 4)
        out["layers"][f"L{layer}"] = row
    return out


def probe_summary(probe: Mapping[str, Any]) -> dict[str, float]:
    """The largest excess over the majority baseline across the layers, per probe (top-level numbers for the log)."""
    rows = list((probe.get("layers") or {}).values())
    out = {}
    for key in ("linear_none", "linear", "mlp"):
        values = [r[key] - r["chance"] for r in rows if key in r]
        if values:
            out[f"probe_{key}_excess"] = round(max(values), 4)
    return out


# --------------------------------------------------------------------------------------------------------------------
# the component
# --------------------------------------------------------------------------------------------------------------------


class EraserComponent(RefitComponent):
    """The eraser refitted in the loop and switched on in every training step (module docstring)."""

    name = "eraser"

    def __init__(self, settings: Settings, ctx: BuildContext):
        super().__init__(RefitSettings(config=settings.config, fit=dict(settings.fit), apply=dict(settings.apply)),
                         ctx)
        self.settings = settings
        self.erasers: list[Eraser] = []
        self.alpha, self.positions = 1.0, "all"
        self.draw_root = Path(ctx.out_dir) / "refits" / self.name / "data"
        self.data_root = Path(ctx.data_dir)

    def refit(self, merged: nn.Module, tokenizer, step: int, out_dir: Path) -> Mapping[str, Any]:
        """The refit of :class:`RefitComponent`, on a new draw of the attacker's sets with ``resample``
        (:func:`draw_sets` under ``refits/eraser/data`` of the run, rewritten at every refit)."""
        self.data_root = Path(self.ctx.data_dir)
        if self.settings.resample:
            seed = refit_seed(self.ctx.seed, self.name, step)
            self.data_root = draw_sets(self.ctx.data_dir, self.draw_root, self.refitter.cfg.fit.train_sets, seed)
        self.refitter.data_dir = self.data_root
        return super().refit(merged, tokenizer, step, out_dir)

    def on_fit(self, merged: nn.Module, tokenizer, cfg, fitted, report: dict) -> Mapping[str, Any]:
        defense = self.refitter.load(cfg, fitted, merged, tokenizer, name=self.served_name)
        self.erasers, self.alpha, self.positions = list(defense.erasers), defense.alpha, defense.positions
        out: dict[str, Any] = {"layers": [e.layer for e in self.erasers], "ranks": [e.rank for e in self.erasers],
                               "max_norm": [e.max_norm for e in self.erasers], "norm_guard": cfg.fit.norm_guard,
                               "alpha": self.alpha, "positions": self.positions,
                               "resampled": self.settings.resample}
        if self.settings.probe:
            s = self.settings
            records = held_out_records(self.data_root, cfg.fit.train_sets, cfg.fit.n_def, s.probe_records,
                                       cfg.fit.seed)
            probe = probe_erasure(merged, tokenizer, cfg, defense, records, mlp=s.probe_mlp, hidden=s.probe_hidden,
                                  steps=s.probe_steps, seed=cfg.fit.seed)
            out["probe"] = probe
            out.update(probe_summary(probe))
        return out

    def train_context(self, model: nn.Module, inputs: Mapping[str, torch.Tensor], step: int,
                      micro: int) -> AbstractContextManager:
        if not self.erasers:
            return nullcontext()
        return erase(model, self.erasers, inputs["labels"], positions=self.positions, alpha=self.alpha)

    def served(self, model: nn.Module):
        """The newest fit as :class:`EraserDefense` on ``model`` (module docstring: serving); None before the first."""
        if self.fitted is None:
            return None
        if self._served is None or self._served.model is not model:
            self._served = EraserDefense(self.served_name, model, self.erasers, positions=self.positions,
                                         alpha=self.alpha)
        return self._served


def build(settings: Settings, ctx: BuildContext) -> EraserComponent:
    """The eraser component of ``settings`` (module docstring)."""
    return EraserComponent(settings, ctx)
