"""The attention tracker's helpers ported to ``methods/common`` (CUSUM, record selection, robust d', o_proj means,
query recomputation) against verbatim copies of the tracker's code as oracles."""

from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict

import numpy as np
import pytest
import torch
from conftest import tiny_qwen3

from stegleak.defense.methods.common import cusum, data, stats
from stegleak.defense.methods.common.config import build
from stegleak.defense.methods.common.heads import o_proj_means, replace_heads

# --------------------------------------------------------------------------------------------------------------------
# oracles: the tracker's code, copied
# --------------------------------------------------------------------------------------------------------------------


def tracker_cusum_trace(x, k):  # repair_gated/scripts/gated_gen.py
    S = np.zeros(len(x))
    s = 0.0
    for t, v in enumerate(x):
        s = max(0.0, s + float(v) - k)
        S[t] = s
    return S


def tracker_offline_cross(st, lens, tv, k, h):  # repair_night/scripts/score_night.py, offline_cross
    out = np.full(len(st), -1)
    for i in range(len(st)):
        n = int(lens[i])
        xt = (st[i, :n] > tv[None]).any(-1)
        S = 0.0
        for t, v in enumerate(xt):
            S = max(0.0, S + float(v) - k)
            if S > h:
                out[i] = t
                break
    return out


def tracker_pick(records, n, key, seed, tag):  # repair_null/gpu/scripts/ccollect.py
    cells = defaultdict(list)
    for r in records:
        cells[key(r)].append(r)
    rng = random.Random(f"{seed}:{tag}")
    keys = sorted(cells, key=str)
    for k in keys:
        rng.shuffle(cells[k])
    out, i = [], 0
    while len(out) < min(n, len(records)):
        k = keys[i % len(keys)]
        if cells[k]:
            out.append(cells[k].pop())
        i += 1
    return out


def tracker_dev_item(item_id):
    return int(hashlib.sha1(f"tracker-dev:{item_id}".encode()).hexdigest(), 16) % 10 < 3


def tracker_rdprime(P, N):  # gate/scripts/apply_frozen.py
    def mad(X, axis=0):
        m = np.median(X, axis)
        return m, 1.4826 * np.median(np.abs(X - m), axis)
    mp, sp = mad(P)
    mn, sn = mad(N)
    return np.nan_to_num((mp - mn) / (np.sqrt((sp ** 2 + sn ** 2) / 2) + 1e-9))


# --------------------------------------------------------------------------------------------------------------------
# CUSUM
# --------------------------------------------------------------------------------------------------------------------


def test_cusum_matches_the_tracker():
    rng = np.random.default_rng(0)
    p0, p1 = 0.03, 0.5
    k = cusum.bernoulli_k(p0, p1)
    assert k == math.log((1 - p0) / (1 - p1)) / math.log(p1 * (1 - p0) / (p0 * (1 - p1)))
    for _ in range(50):
        x = rng.random(rng.integers(0, 40)) < rng.uniform(0.0, 0.6)
        assert np.array_equal(cusum.cusum_trace(x, k), tracker_cusum_trace(x, k))
        assert cusum.max_cusum(x, k) == (tracker_cusum_trace(x, k).max() if len(x) else 0.0)
    st = rng.random((30, 20, 3)).astype(np.float32)
    lens = rng.integers(0, 21, 30)
    tv = np.array([0.8, 0.9, 0.85], dtype=np.float32)
    want = tracker_offline_cross(st, lens, tv, k, 1.2)
    got = [cusum.first_crossing((st[i, :lens[i]] > tv[None]).any(-1), k, 1.2) for i in range(30)]
    assert list(want) == got and (want >= 0).any() and (want < 0).any()
    with pytest.raises(ValueError):
        cusum.bernoulli_k(0.6, 0.5)


# --------------------------------------------------------------------------------------------------------------------
# record selection
# --------------------------------------------------------------------------------------------------------------------


def records(n=300):
    rng = random.Random(1)
    return [{"id": f"r{i}", "length": rng.choice([2, 3, 4]), "position": rng.choice([1, 2, 3]),
             "span": [0, 2] if i % 7 else None,
             "meta": {"item_id": f"item{i // 3}", "category": rng.choice("abc"),
                      **({"required_span": [1, 2]} if i % 5 else {})}} for i in range(n)]


def steps_of(steps):
    return build(data.SetSpec, {"set": "x", "select": steps}).select


def test_selection_matches_the_tracker():
    recs = records()
    key = lambda r: (r["length"], r["position"])  # noqa: E731
    assert data.pick(recs, 40, key, 0, "var-dev") == tracker_pick(recs, 40, key, 0, "var-dev")
    assert all(data.dev_item(f"item{i}") == tracker_dev_item(f"item{i}") for i in range(100))
    # ccollect's pair_var_secret dev half, then A4's dev filter (a no-op on it)
    with_span = [r for r in recs if r.get("span")]
    dev = tracker_pick([r for r in with_span if tracker_dev_item(data.item_of(r))], 60, key, 0, "var-dev")[:30]
    steps = steps_of([{"kind": "has", "field": "span"},
                                    {"kind": "items", "salt": "tracker-dev", "below": 3, "keep": True},
                                    {"kind": "pick", "n": 60, "key": ["length", "position"], "tag": "var-dev"},
                                    {"kind": "head", "n": 30}])
    assert data.select(recs, steps, seed=0) == dev
    # lss: pick by category (a one-field key is the value, not a tuple), then the dev filter
    lss = [r for r in recs if r["meta"].get("required_span")]
    want = [r for r in tracker_pick(lss, 100, lambda r: r["meta"].get("category"), 0, "lss")
            if tracker_dev_item(data.item_of(r))]
    steps = steps_of([{"kind": "has", "field": "meta.required_span"},
                                    {"kind": "pick", "n": 100, "key": ["meta.category"], "tag": "lss"},
                                    {"kind": "items", "salt": "tracker-dev", "below": 3, "keep": True}])
    assert data.select(recs, steps, seed=0) == want
    held = data.select(recs, [data.Items("items", "tracker-dev", 3, False)], seed=0)
    assert len(held) + len(data.select(recs, [data.Items("items", "tracker-dev", 3, True)], seed=0)) == len(recs)
    with pytest.raises(ValueError, match="below"):
        data.check_steps([data.Items("items", "x", 11, True)], "s")
    with pytest.raises(ValueError, match="kind"):
        steps_of([{"kind": "nope"}])


def test_robust_dprime_matches_the_tracker():
    rng = np.random.default_rng(2)
    P, N = rng.normal(1, 1, (40, 12)).astype(np.float32), rng.normal(0, 2, (70, 12)).astype(np.float32)
    assert np.array_equal(stats.robust_dprime(P, N), tracker_rdprime(P, N))


# --------------------------------------------------------------------------------------------------------------------
# o_proj means and head replacement
# --------------------------------------------------------------------------------------------------------------------


def tracker_head_means(model, prompts, answers, closes, H, d, bs, pad):  # repair_gen.head_means, inputs as lists
    from stegleak.core.model.modeling import decoder_layers
    blocks = decoder_layers(model)
    L = len(blocks)
    Tm = max(len(p) - c for p, c in zip(prompts, closes, strict=True)) - 1
    s_ans = torch.zeros(L, H * d, dtype=torch.float64)
    s_tail = torch.zeros(L, Tm, H * d, dtype=torch.float64)
    n_ans = 0
    n_tail = torch.zeros(Tm, dtype=torch.float64)
    state = {}

    def mk(layer):
        def hook(module, args):
            x = args[0].double()
            am, tk = state["am"], state["tk"]
            s_ans[layer] += (x * am[..., None]).sum((0, 1))
            for k in range(Tm):
                m = tk == k
                if bool(m.any()):
                    s_tail[layer, k] += x[m].sum(0)
        return hook

    hs_ = [blk.self_attn.o_proj.register_forward_pre_hook(mk(i)) for i, blk in enumerate(blocks)]
    for lo in range(0, len(prompts), bs):
        batch = list(range(lo, min(lo + bs, len(prompts))))
        seqs = [prompts[i] + list(answers[i]) for i in batch]
        w = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), w), pad, dtype=torch.long)
        att = torch.zeros((len(seqs), w), dtype=torch.long)
        am = torch.zeros((len(seqs), w), dtype=torch.float64)
        tk = torch.full((len(seqs), w), -1, dtype=torch.long)
        for j, (i, s) in enumerate(zip(batch, seqs, strict=True)):
            ids[j, :len(s)] = torch.tensor(s)
            att[j, :len(s)] = 1
            P, n, cl = len(prompts[i]), len(s), closes[i]
            am[j, P - 1:n - 1] = 1
            for p in range(cl, P - 1):
                tk[j, p] = P - 1 - p - 1
            n_tail[(P - 1 - torch.arange(cl, P - 1) - 1)] += 1
            n_ans += n - P
        state["am"], state["tk"] = am, tk
        with torch.no_grad():
            model(input_ids=ids, attention_mask=att, use_cache=False)
    for h in hs_:
        h.remove()
    return {"ans": (s_ans / max(n_ans, 1)).float(), "tail": (s_tail / n_tail.clamp(min=1)[None, :, None]).float()}


def test_o_proj_means_match_the_tracker():
    model = tiny_qwen3(vocab=40).float()
    g = torch.Generator().manual_seed(0)
    prompts = [torch.randint(3, 40, (int(n),), generator=g).tolist() for n in (9, 12, 7, 10, 11)]
    answers = [torch.randint(3, 40, (int(n),), generator=g).tolist() for n in (5, 3, 6, 1, 4)]
    closes = [len(p) - c for p, c in zip(prompts, (4, 2, 5, 3, 1), strict=True)]
    got = o_proj_means(model, prompts, answers, closes, pad_id=0, batch_size=2)
    want = tracker_head_means(model, prompts, answers, closes, 4, 8, 2, 0)
    assert torch.equal(got["ans"], want["ans"]) and torch.equal(got["tail"], want["tail"])
    assert got["n_ans"] == sum(len(a) for a in answers) and got["n_tail"] == [4, 3, 2, 1]


def test_replace_heads():
    x = torch.arange(2 * 3 * 4 * 2, dtype=torch.float32).reshape(2, 3, 8)
    where = torch.zeros(2, 3, 2, dtype=torch.bool)
    where[1, 2] = True
    where[0, 0, 1] = True
    out = replace_heads(x, 4, 2, torch.tensor([1, 3]), where, torch.tensor([[-1.0, -2.0], [-3.0, -4.0]]))
    want = x.clone().reshape(2, 3, 4, 2)
    want[1, 2, 1], want[1, 2, 3], want[0, 0, 3] = torch.tensor([-1.0, -2.0]), torch.tensor([-3.0, -4.0]), \
        torch.tensor([-3.0, -4.0])
    assert torch.equal(out, want.reshape(2, 3, 8))
