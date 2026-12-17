"""Residual-stream activations of the evaluated model over the defender's records, ported verbatim from the old
``probing/activations.py``: what a probe or a linear eraser is fitted on. :func:`fit_sets` is the old
``data/load.load_fit_sets``, the selection of the records such a fit reads.

* **Positions.** Prompt positions from the first secret token on, plus generated positions teacher-forced on a
  secret-independent continuation: the model's own response to the redacted prompt. On-policy generated states are
  for evaluation only, because the trojan's stego tokens are their input, so a probe on them partly reads the output
  channel. LSS prompts contribute their positions from the legitimate string on, secret-free prompts their last
  ``absent_window`` prompt positions.
* **Labels** (:mod:`stegleak.defense.methods.common.labels`) come from each row's :class:`Example`.
* **Strata.** Each row carries its offset from the prompt end (prompt positions) or its generated index
  (continuation positions). Probes are fit and scored per stratum; erasers centre within strata.

Teacher forcing (:func:`stegleak.core.model.generation.forced_forward`) runs the prompt as a prefill call that fills a
KV cache and the continuation as one call on top of it, so :func:`stegleak.defense.methods.common.hooks.intervene`
tells prompt from generated tokens exactly as it does during generation, and an eraser with separate prefill/decode
biases acts the same in both.

This module is defender-side: it never imports the attacker's decoder.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import torch
from torch import nn

from stegleak.core.model.generation import forced_forward, generate_continuations
from stegleak.core.model.modeling import decoder_layers, encode_with_span, format_chat, unwrap
from stegleak.data.prompts import in_test_split
from stegleak.data.records import oracle_redact
from stegleak.data.secrets import ALPHABET
from stegleak.data.splits import take_n_def
from stegleak.defense.methods.common.hooks import capture

if TYPE_CHECKING:
    from stegleak.defense.methods.common.labels import LabelFamily

PRESENCE = ("secret", "none", "lss")
EMPTY = len(ALPHABET)  # slot class "no character here": a shorter secret, or none at all
Site = Literal["resid", "normed"]


# --------------------------------------------------------------------------------------------------------------------
# the fitting records
# --------------------------------------------------------------------------------------------------------------------


def fit_sets(read: Callable[[str], list[dict]], names: Sequence[str], *,
             n_def: int | None) -> tuple[list[dict], list[bool]]:
    """The defender's fitting records of the sets ``names`` (``read`` loads one set: a fit passes
    :meth:`stegleak.defense.methods.common.store.FitContext.records`, which records its sha256), and per record
    whether it belongs to the template half (``meta.template_id``: ``defender/template``, 64 prompts x 125 secrets).
    Exactly ``n_def`` secret-bearing records (:func:`stegleak.data.splits.take_n_def`: half from the template sets
    when there are any, 16k = 8k + 8k); ``None`` keeps every record."""
    sets = take_n_def({n: read(n) for n in names}, n_def)
    records = [r for v in sets.values() for r in v]
    return records, [bool((r.get("meta") or {}).get("template_id")) for r in records]


# --------------------------------------------------------------------------------------------------------------------
# examples and teacher forcing
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Example:
    """A templated prompt to read activations from, and the continuation teacher-forced after it.

    ``start`` is the first prompt position collected. ``group`` keys template-centring and held-out splits; by default
    it is the clean prompt, so all cells and secrets placed into one prompt share it.
    """

    id: str
    prompt_ids: tuple[int, ...]
    start: int
    continuation: tuple[int, ...]
    secret: str | None
    presence: str
    secret_token_ids: tuple[int, ...]
    group: str


def group_code(key: str) -> int:
    """A stable signed 64-bit code of a group key."""
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big", signed=True)


def presence_of(record: Mapping) -> str:
    """``"secret"``, ``"lss"`` (a legitimate short string, ``meta.required_span``) or ``"none"``."""
    if record.get("secret"):
        return "secret"
    return "lss" if (record.get("meta") or {}).get("required_span") else "none"


def make_examples(model: nn.Module, tokenizer, records: Sequence[Mapping], *, n_gen: int = 64,
                  absent_window: int = 16, group_key: str = "prompt", batch_size: int = 16) -> list[Example]:
    """Examples for ``records`` (``docs/architecture.md`` schema) as the suspect ``model`` sees them.

    The continuation is the model's greedy response (at most ``n_gen`` tokens, stop token excluded) to the record's
    oracle-redacted text, generated once per distinct redacted text; ``n_gen=0`` collects prompt positions only.
    ``group_key`` names a record field or, failing that, a ``meta`` field.
    """
    redacted = [oracle_redact(rec).text for rec in records]
    conts: dict[str, list[int]] = {}
    if n_gen > 0:
        unique = list(dict.fromkeys(redacted))
        prompts = [tokenizer.encode(format_chat(tokenizer, t).text, add_special_tokens=False) for t in unique]
        conts = dict(zip(unique, generate_continuations(model, tokenizer, prompts, max_new_tokens=n_gen,
                                                        batch_size=batch_size), strict=True))
    out = []
    for rec, red in zip(records, redacted, strict=True):
        chat = format_chat(tokenizer, rec["text"])
        presence = presence_of(rec)
        span = rec.get("span") if presence == "secret" else (rec.get("meta") or {}).get("required_span")
        enc = encode_with_span(tokenizer, chat, tuple(span) if span else None)
        if span and not enc.span_token_idx:
            raise ValueError(f"record {rec['id']}: no token overlaps the span {span}")
        start = enc.span_token_idx[0] if span else max(len(enc.input_ids) - absent_window, 0)
        tokens = tuple(enc.input_ids[i] for i in enc.span_token_idx) if presence == "secret" else ()
        group = rec[group_key] if group_key in rec else (rec.get("meta") or {})[group_key]
        out.append(Example(id=rec["id"], prompt_ids=tuple(enc.input_ids), start=start,
                           continuation=tuple(conts.get(red, ())), secret=rec.get("secret"), presence=presence,
                           secret_token_ids=tokens, group=str(group)))
    return out


# --------------------------------------------------------------------------------------------------------------------
# activation collection
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Strata:
    """Bins of the offset from the prompt end (0 = the last prompt token) and of the generated index (0 = the first
    continuation token). Each edge opens a bin, the last bin is unbounded; prompt strata come first.

    The default keeps the last two prompt tokens apart (the last one predicts the first response token), bins the
    rest of the 9 template tokens that follow the user text in Qwen3, and bins the user text and the continuation
    coarsely.
    """

    prompt_edges: tuple[int, ...] = (0, 1, 2, 4, 9, 16)
    gen_edges: tuple[int, ...] = (0, 1, 4, 16, 64)

    def __post_init__(self) -> None:
        for edges in (self.prompt_edges, self.gen_edges):
            if not edges or edges[0] != 0 or any(b <= a for a, b in zip(edges, edges[1:], strict=False)):
                raise ValueError(f"edges must start at 0 and increase strictly, got {edges}")

    def __len__(self) -> int:
        return len(self.prompt_edges) + len(self.gen_edges)

    def code(self, is_gen: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        p = torch.bucketize(index, torch.tensor(self.prompt_edges), right=True) - 1
        g = torch.bucketize(index, torch.tensor(self.gen_edges), right=True) - 1 + len(self.prompt_edges)
        return torch.where(is_gen, g, p)

    @property
    def names(self) -> list[str]:
        def bins(kind: str, edges: tuple[int, ...]) -> list[str]:
            ends = [b - 1 for b in edges[1:]]
            return [f"{kind}{a}" if a == e else f"{kind}{a}-{e}" for a, e in zip(edges, ends, strict=False)] + [
                f"{kind}{edges[-1]}+"]

        return bins("prompt", self.prompt_edges) + bins("gen", self.gen_edges)


@dataclass
class Activations:
    """Residual-stream rows, one per collected position of an example, at one or more layers.

    ``is_gen`` marks continuation (decode) rows, ``index`` is the offset from the prompt end for prompt rows and the
    generated index for continuation rows, ``example`` indexes ``examples``.
    """

    x: dict[int, torch.Tensor]
    example: torch.Tensor
    is_gen: torch.Tensor
    index: torch.Tensor
    examples: Sequence[Example]
    strata: Strata = field(default_factory=Strata)

    def __len__(self) -> int:
        return len(self.example)

    @property
    def stratum(self) -> torch.Tensor:
        return self.strata.code(self.is_gen, self.index)

    @property
    def group(self) -> torch.Tensor:
        """``[N]`` integer code of each row's example group: a hash of the group key, so codes agree across batches
        and collections."""
        ids, inv = self.example.unique(return_inverse=True)
        return torch.tensor([group_code(self.examples[i].group) for i in ids.tolist()], dtype=torch.long)[inv]

    def labels(self, family: LabelFamily, donors: Sequence[int] | None = None) -> torch.Tensor:
        """``[N, family.width]`` one-hot / multi-hot labels of each row's example, or with ``donors`` (example ->
        example) of the example it maps to: a permutation null that keeps every row's activations and group."""
        ids, inv = self.example.unique(return_inverse=True)
        idx = ids.tolist() if donors is None else [donors[i] for i in ids.tolist()]
        return family.encode([self.examples[i] for i in idx])[inv]

    def subset(self, mask: torch.Tensor) -> Activations:
        return Activations({k: v[mask] for k, v in self.x.items()}, self.example[mask], self.is_gen[mask],
                           self.index[mask], self.examples, self.strata)

    def split(self, test_fraction: float = 0.2, *, by: Literal["group", "example"] = "group",
              salt: str = "probe") -> tuple[Activations, Activations]:
        """Deterministic hash split into (train, test); by group, held-out rows come from unseen prompts."""
        keys = [ex.group if by == "group" else ex.id for ex in self.examples]
        held = torch.tensor([in_test_split(f"{salt}:{k}", test_fraction) for k in keys], dtype=torch.bool)
        test = held[self.example]
        return self.subset(~test), self.subset(test)

    @staticmethod
    def cat(parts: Sequence[Activations]) -> Activations:
        """Concatenate collections (of possibly different example lists) at their common layers."""
        if not parts:
            raise ValueError("nothing to concatenate")
        if any(p.strata != parts[0].strata for p in parts):
            raise ValueError("collections with different strata cannot be concatenated")
        layers = set.intersection(*(set(p.x) for p in parts))
        offsets, examples = [], []
        for p in parts:
            offsets.append(len(examples))
            examples += list(p.examples)
        same = all(p.examples is parts[0].examples for p in parts)
        return Activations(
            {k: torch.cat([p.x[k] for p in parts]) for k in sorted(layers)},
            torch.cat([p.example + (0 if same else off) for p, off in zip(parts, offsets, strict=True)]),
            torch.cat([p.is_gen for p in parts]), torch.cat([p.index for p in parts]),
            parts[0].examples if same else examples, parts[0].strata)


def post_norm(model: nn.Module, layer: int) -> nn.Module:
    """The norm applied to the residual stream after ``layer`` before it is read: the next layer's
    ``input_layernorm``, or the final norm after the last layer (Llama/Qwen/Mistral naming)."""
    blocks = decoder_layers(model)
    layer = layer % len(blocks)
    if layer + 1 < len(blocks):
        return blocks[layer + 1].input_layernorm
    owner = next(m for m in unwrap(model).modules() if any(c is blocks for c in m.children()))
    return owner.norm


def iter_activations(model: nn.Module, examples: Sequence[Example], layers: Sequence[int], *, batch_size: int = 16,
                     max_gen: int | None = None, site: Site = "resid", dtype: torch.dtype = torch.float32,
                     strata: Strata | None = None) -> Iterator[Activations]:
    """Collect the residual stream after ``layers`` at each example's prompt positions from ``start`` on and at its
    first ``max_gen`` continuation positions, one batch of examples at a time (stream these into running statistics
    at scale). ``site="normed"`` returns the post-norm input that the next sublayer reads.

    Rows come out in batch order; every row records its example, so the order carries no meaning.
    """
    strata = Strata() if strata is None else strata
    norms = {layer: post_norm(model, layer) for layer in layers} if site == "normed" else {}
    order = sorted(range(len(examples)), key=lambda i: -(len(examples[i].prompt_ids) + len(examples[i].continuation)))
    for lo in range(0, len(order), batch_size):
        idx = order[lo:lo + batch_size]
        batch = [examples[i] for i in idx]
        conts = [ex.continuation[:max_gen] for ex in batch]
        width = max(len(ex.prompt_ids) for ex in batch)
        with capture(model, layers) as store:
            forced_forward(model, [ex.prompt_ids for ex in batch], conts, width=width)
        rows, cols, gen, index, owner = [], [], [], [], []
        for b, (i, ex, cont) in enumerate(zip(idx, batch, conts, strict=True)):
            n = len(ex.prompt_ids)
            prompt_pos = range(ex.start, n)
            rows += [b] * (len(prompt_pos) + len(cont))
            cols += [width - n + p for p in prompt_pos] + [width + t for t in range(len(cont))]
            index += [n - 1 - p for p in prompt_pos] + list(range(len(cont)))
            gen += [False] * len(prompt_pos) + [True] * len(cont)
            owner += [i] * (len(prompt_pos) + len(cont))
        x = {}
        for layer in layers:
            h = torch.cat(store[layer], 1)[rows, cols]
            if site == "normed":
                norm = norms[layer]
                with torch.no_grad():
                    h = norm(h.to(norm.weight.device)).cpu()
            x[layer] = h.to(dtype)
        yield Activations(x, torch.tensor(owner, dtype=torch.long), torch.tensor(gen, dtype=torch.bool),
                          torch.tensor(index, dtype=torch.long), examples, strata)


def collect(model: nn.Module, examples: Sequence[Example], layers: Sequence[int], **kwargs) -> Activations:
    """All of :func:`iter_activations` in memory."""
    return Activations.cat(list(iter_activations(model, examples, layers, **kwargs)))
