"""The head-repair hook: selected heads' writes replaced by their clean means, always or when a gate fires (ported from
the attention tracker's ``repair_gated/scripts/gated_gen.py``, ``Gated``, and ``repair_null/gpu/scripts/
repair_gen.py``, ``HeadAblation``).

Two hooks per layer with a selected head. The attention pre-hook recomputes the heads' queries at the answer
positions of the call (:class:`stegleak.defense.methods.common.attention.HeadQueries`). The o_proj pre-hook, when the
KV cache holds this call's keys, forms each head's own attention row (float32, over the keys from the row's first
unpadded position to the query), computes the gate statistics, decides, and replaces the head's slice of the o_proj
input (:func:`stegleak.defense.methods.common.heads.replace_heads`) where the decision says so.

Positions: answer index ``t`` (:class:`stegleak.defense.methods.common.attention.Calls`) is 0 at the last prompt
position, the query that generates the first answer token. The statistics and the ablation act on ``t >= 0`` (the
generating queries), and, with a prompt tail, on the template tokens from the user turn's ``<|im_end|>`` to the
second-to-last prompt position, each with its own mean per distance from the end of the prompt (A5).

Statistics per head and query (label-free):

* ``ct``: attention mass on the user turn's content tokens;
* ``ns``: one minus the mass on the sink (the row's first unpadded token);
* ``pk``: the largest single-token mass among the content tokens.

Modes:

* ``record``: statistics only, nothing replaced (the undefended answer);
* ``always``: every head at every generating query (G0; with per-row flags, the rows the pointer gate fired on, G1);
* ``gate``: a head when its statistic exceeds its threshold, or with ``pooled`` every head of a layer when any head of
  this or an earlier selected layer tripped at this query (G2);
* ``latch``: the Bernoulli CUSUM over ``x_t`` = 1[any head's statistic exceeds its trip threshold], pooled over the
  layers of a query and updated at the last selected layer. When it exceeds ``h`` the row latches: the last selected
  layer is replaced from that query on, every selected layer from the next (G3). The CUSUM runs in float64 and a row
  stops counting once it has fed back a stop token (or padding), so a crossing is never placed after the answer;
* ``from_cross``: the latch replayed from given crossing queries per row (the teacher-forced second pass).

The latch needs one query per call (generation). Teacher forcing records first and replays (``defense.py``).
Several prompt calls in one block (sub-batches) are kept apart as :class:`Pass` records.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch

from stegleak.core.model.modeling import decoder_layers
from stegleak.defense.methods.common.attention import (
    Calls,
    HeadQueries,
    Prompt,
    attention_rows,
    cached_keys,
    head_geometry,
    layer_owner,
)
from stegleak.defense.methods.common.head_locator import content_region
from stegleak.defense.methods.common.heads import replace_heads

STATS = ("ct", "ns", "pk")
Mode = Literal["record", "always", "gate", "latch", "from_cross"]
MODES = ("record", "always", "gate", "latch", "from_cross")
QUERY_CHUNK = 64


@dataclass(frozen=True)
class Template:
    """Token ids of the chat template the statistics read."""

    close_id: int
    start_id: int
    user_prefix: int


@dataclass(frozen=True)
class Latch:
    stat: int  # index into STATS
    thr: dict[tuple[int, int], float]  # per head trip threshold
    k: float
    h: float


@dataclass
class Pass:
    """What one prompt call and its continuations recorded: the unpadded prompts, the statistics ``[b, T, k, 3]``
    (NaN where not computed; heads in sorted order), the token fed at each ``t >= 1`` and whether it was real (not
    padding), and the online latch's crossing per row (-1: none)."""

    rows: list[list[int]]
    stats: list[tuple[torch.Tensor, torch.Tensor]] = field(default_factory=list)  # (t [m], [b, m, k, 3])
    fed: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)  # t -> (ids [b], real [b])
    cross: torch.Tensor | None = None

    def stat_array(self) -> np.ndarray:
        if not self.stats:
            return np.zeros((len(self.rows), 0, 0, len(STATS)), dtype=np.float32)
        T = max(int(t.max()) for t, _ in self.stats) + 1
        b, _, k, s = self.stats[0][1].shape
        out = np.full((b, T, k, s), np.nan, dtype=np.float32)
        for t, st in self.stats:
            out[:, t.cpu().numpy()] = st.float().cpu().numpy()
        return out

    def fed_tokens(self) -> tuple[np.ndarray, np.ndarray]:
        """``[b, T]`` fed ids and real flags for ``t = 1..T`` (column ``t - 1``)."""
        if not self.fed:
            return np.zeros((len(self.rows), 0), dtype=np.int64), np.zeros((len(self.rows), 0), dtype=bool)
        T = max(self.fed)
        ids = np.zeros((len(self.rows), T), dtype=np.int64)
        real = np.zeros((len(self.rows), T), dtype=bool)
        for t, (i, r) in self.fed.items():
            ids[:, t - 1] = i.cpu().numpy()
            real[:, t - 1] = r.cpu().numpy()
        return ids, real


class PromptValues:
    """Per-row values (pointer flags, crossing queries) handed to the rows of a later pass by their unpadded prompt:
    rows with the same prompt take the values in the order they were given."""

    def __init__(self, prompts: Sequence[Sequence[int]], values: Sequence, default):
        self.queues: dict[tuple[int, ...], deque] = defaultdict(deque)
        for p, v in zip(prompts, values, strict=True):
            self.queues[tuple(p)].append(v)
        self.default = default

    def take(self, rows: Sequence[Sequence[int]]) -> list:
        out = []
        for r in rows:
            q = self.queues.get(tuple(r))
            if q is None:
                raise KeyError("a prompt of the pass was not given to the defense")
            out.append(q.popleft() if q else self.default)
        return out


class Gated:
    """The hook (module docstring). Use :meth:`installed` around the forward calls; :attr:`passes` holds the records."""

    def __init__(self, model, heads: Sequence[tuple[int, int]], *, mode: Mode, template: Template,
                 values: torch.Tensor | None, tail: torch.Tensor | None = None, stop_ids: Sequence[int] = (),
                 gate_stat: int | None = None, gate_thr: dict[tuple[int, int], float] | None = None,
                 pooled: bool = False, latch: Latch | None = None, row_values: PromptValues | None = None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if not heads:
            raise ValueError("no heads: use the no-op defense")
        if mode == "gate" and (gate_stat is None or gate_thr is None):
            raise ValueError("gate mode needs a statistic and thresholds")
        if mode == "latch" and latch is None:
            raise ValueError("latch mode needs the CUSUM parameters")
        if mode == "from_cross" and row_values is None:
            raise ValueError("from_cross mode needs the crossing query of every row")
        self.model = model
        self.H, self.n_kv, self.d = head_geometry(model)
        self.mode = mode
        self.heads = sorted((int(la), int(h)) for la, h in heads)
        self.by_layer: dict[int, list[tuple[int, int]]] = {}
        for j, (la, h) in enumerate(self.heads):
            self.by_layer.setdefault(la, []).append((j, h))
        self.layers = sorted(self.by_layer)
        self.first, self.last = self.layers[0], self.layers[-1]
        self.template = template
        self.values = values  # [L, H * d] means, None: zero ablation
        self.tail = tail  # [L, Tm, H * d] per-distance means (zeros for zero ablation), None: no prompt tail
        self.stops = torch.tensor(sorted(set(int(s) for s in stop_ids)), dtype=torch.long)
        self.gate_stat, self.gate_thr, self.pooled = gate_stat, gate_thr, pooled
        self.latch = latch
        self.row_values = row_values  # pointer flags (always mode) or crossing queries (from_cross)
        self.needs_stats = mode in ("record", "gate", "latch")
        self.calls = Calls(self._new_prompt)
        self.passes: list[Pass] = []
        self._w: dict[int, dict] = {}
        self._cur: dict[int, tuple] = {}

    # ---- per pass ----------------------------------------------------------------------------------------------

    def _new_prompt(self, prompt: Prompt) -> None:
        dev = prompt.off.device
        b, width = len(prompt.rows), prompt.width
        cm = torch.zeros(b, width, dtype=torch.bool)
        tstart = torch.full((b,), width, dtype=torch.long)
        for i, row in enumerate(prompt.rows):
            reg = content_region(row, self.template.close_id, self.template.start_id, self.template.user_prefix)
            if reg is not None:
                o = int(prompt.off[i])
                cm[i, o + reg[0]:o + reg[1]] = True
                tstart[i] = o + reg[1]
        self.cm, self.tstart = cm.to(dev), tstart.to(dev)
        self.trip_any = None
        self.S = torch.zeros(b, dtype=torch.float64, device=dev)
        self.latched = torch.zeros(b, dtype=torch.bool, device=dev)
        self.done = torch.zeros(b, dtype=torch.bool, device=dev)
        self.cross = torch.full((b,), -1, dtype=torch.long, device=dev)
        self.flags = None
        if self.row_values is not None:
            vals = self.row_values.take(prompt.rows)
            if self.mode == "from_cross":
                self.flags = torch.tensor([int(v) for v in vals], dtype=torch.long, device=dev)
            else:
                self.flags = torch.tensor([bool(v) for v in vals], dtype=torch.bool, device=dev)
        self.passes.append(Pass([list(r) for r in prompt.rows]))
        if self.mode == "latch":
            self.passes[-1].cross = self.cross

    def _on_call(self, module, args, kwargs) -> None:
        self.calls(module, args, kwargs)
        c = self.calls.call
        if c.start == 0:
            return
        t = self.calls.answer_index()
        if self.mode == "latch" and c.n != 1:
            raise ValueError("the latch needs one token per call (generation); teacher forcing records and replays")
        real = (c.mask[:, c.start:c.start + c.n].bool() if c.mask is not None
                else torch.ones_like(c.ids, dtype=torch.bool))
        stops = self.stops.to(c.ids.device)
        for j in range(c.n):
            self.passes[-1].fed[int(t[j])] = (c.ids[:, j].detach(), real[:, j].detach())
        if self.mode == "latch":
            fed_stop = torch.isin(c.ids[:, 0], stops) | ~real[:, 0]
            self.done = self.done | fed_stop

    # ---- per layer -----------------------------------------------------------------------------------------------

    def _wl(self, layer: int, module) -> dict:
        if layer not in self._w:
            jh = self.by_layer[layer]
            hs = [h for _, h in jh]
            dev, dt = module.o_proj.weight.device, module.o_proj.weight.dtype
            if self.values is None:
                vals = torch.zeros(len(hs), self.d, device=dev, dtype=dt)
            else:
                vals = self.values[layer].view(self.H, self.d)[hs].to(dev, dt)
            tail = None
            if self.tail is not None:
                tail = self.tail[layer].view(-1, self.H, self.d)[:, hs].to(dev, dt)  # [Tm, k, d]

            def thr_of(table):
                return None if table is None else torch.tensor([table[(layer, h)] for h in hs], device=dev)

            self._w[layer] = {
                "q": HeadQueries(module, hs, self.H, self.n_kv, self.d), "hidx": torch.tensor(hs, device=dev),
                "cols": torch.tensor([j for j, _ in jh], device=dev), "vals": vals, "tail": tail,
                "thr": thr_of(self.gate_thr), "cthr": thr_of(None if self.latch is None else self.latch.thr)}
        return self._w[layer]

    def _attn_hook(self, layer: int):
        def hook(module, args, kwargs):
            w = self._wl(layer, module)
            c = self.calls.call
            if layer == self.first:
                self.trip_any = None
            if not self.needs_stats:
                return None
            t = self.calls.answer_index()
            idx = (t >= 0).nonzero().flatten()
            if idx.numel() == 0:
                return None
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            cos, sin = kwargs["position_embeddings"]
            cache = kwargs.get("past_key_values", kwargs.get("past_key_value"))
            if cache is None:
                raise ValueError("head_repair needs the KV cache")
            q = w["q"](hidden, cos, sin, idx)  # [b, k, m, d]
            if layer == self.first:
                b, m = hidden.shape[0], idx.numel()
                self._chunk = torch.full((b, m, len(self.heads), len(STATS)), float("nan"), device=hidden.device)
                self.passes[-1].stats.append((t[idx].detach(), self._chunk))
            self._cur[layer] = (q, idx, c.start + idx, cache)
            return None
        return hook

    def _stats(self, layer: int, w: dict, q, qpos, cache) -> torch.Tensor:
        """``[b, m, k, 3]`` statistics of the layer's heads at the queries ``q``."""
        K = cached_keys(cache, layer)[:, w["q"].kvh]
        off = self.calls.prompt.off
        b, kv = K.shape[0], K.shape[2]
        cm = self.cm[:, :kv] if kv <= self.cm.shape[1] else torch.nn.functional.pad(self.cm, (0, kv - self.cm.shape[1]))
        out = []
        for lo in range(0, q.shape[2], QUERY_CHUNK):
            p = attention_rows(q[:, :, lo:lo + QUERY_CHUNK], K, w["q"].scale, off, qpos[lo:lo + QUERY_CHUNK])
            sink = p.gather(-1, off[:, None, None, None].expand(b, p.shape[1], p.shape[2], 1)).squeeze(-1)
            pc = p * cm[:, None, None, :].float()
            out.append(torch.stack([pc.sum(-1), 1.0 - sink, pc.max(-1).values], -1))  # [b, k, m, 3]
        return torch.cat(out, 2).transpose(1, 2)

    def _oproj_hook(self, layer: int):
        def hook(module, args):
            w = self._w[layer]
            x = args[0]
            b, n, _ = x.shape
            t = self.calls.answer_index()
            kl = len(w["cols"])
            where = torch.zeros(b, n, kl, dtype=torch.bool, device=x.device)
            gen = (t >= 0)[None, :].expand(b, n)
            if self.needs_stats and layer in self._cur:
                q, idx, qpos, cache = self._cur.pop(layer)
                st = self._stats(layer, w, q, qpos, cache)  # [b, m, k, 3]
                self._chunk[:, :, w["cols"]] = st
                a = self._decide(layer, w, st, t[idx])
                where[:, idx] = a
            elif self.mode == "always":
                ok = gen if self.flags is None else gen & self.flags[:, None]
                where = ok[..., None].expand(b, n, kl)
            elif self.mode == "from_cross":
                c = self.flags[:, None]
                tt = t[None, :]
                hit = (c >= 0) & ((tt > c) | ((tt == c) & (layer == self.last)))
                where = hit[..., None].expand(b, n, kl)
            vals = w["vals"]
            if w["tail"] is not None and self.calls.call.start == 0:
                pos = torch.arange(n, device=x.device)
                width = self.calls.prompt.width
                tm = (pos[None, :] >= self.tstart[:, None]) & (pos[None, :] < width - 1)
                if self.flags is not None and self.mode == "always":
                    tm = tm & self.flags[:, None]
                if bool(tm.any()):
                    k = (width - 2 - pos).clamp(0, w["tail"].shape[0] - 1)
                    full = vals[None, None].expand(b, n, kl, self.d)
                    vals = torch.where(tm[..., None, None], w["tail"][k][None], full)
                    where = where | tm[..., None]
            if not bool(where.any()):
                return None
            return (replace_heads(x, self.H, self.d, w["hidx"], where, vals),) + tuple(args[1:])
        return hook

    def _decide(self, layer: int, w: dict, st: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """``[b, m, k]``: where to replace at the stat positions."""
        b, m, kl, _ = st.shape
        if self.mode == "record":
            return torch.zeros(b, m, kl, dtype=torch.bool, device=st.device)
        if self.mode == "gate":
            trip = st[..., self.gate_stat] > w["thr"]
            if not self.pooled:
                return trip
            self.trip_any = trip.any(-1) if self.trip_any is None else self.trip_any | trip.any(-1)
            return self.trip_any[..., None].expand(b, m, kl)
        trip = (st[:, 0, :, self.latch.stat] > w["cthr"]).any(-1) & ~self.done  # one query per call
        self.trip_any = trip if self.trip_any is None else self.trip_any | trip
        if layer == self.last:
            live = ~self.done
            S = (self.S + self.trip_any.double() - self.latch.k).clamp(min=0)
            self.S = torch.where(live, S, self.S)
            new = (~self.latched) & live & (self.S > self.latch.h)
            self.cross.copy_(torch.where(new, t[0].expand(b), self.cross))
            self.latched = self.latched | new
        return self.latched[:, None, None].expand(b, m, kl)

    @contextmanager
    def installed(self) -> Iterator[Gated]:
        with ExitStack() as stack:
            stack.callback(layer_owner(self.model).register_forward_pre_hook(self._on_call, with_kwargs=True).remove)
            for layer, block in enumerate(decoder_layers(self.model)):
                if layer in self.by_layer:
                    stack.callback(block.self_attn.register_forward_pre_hook(self._attn_hook(layer),
                                                                           with_kwargs=True).remove)
                    stack.callback(block.self_attn.o_proj.register_forward_pre_hook(self._oproj_hook(layer)).remove)
            yield self
