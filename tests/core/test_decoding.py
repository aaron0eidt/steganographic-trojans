"""Faster decoding (:mod:`stegleak.core.model.decoding`): the reserved KV cache holds and serves what transformers'
DynamicCache does (bit for bit on CPU), the grouped-query SDPA path computes transformers' SDPA attention and hands
every call it does not stack to transformers' own function, the lean loop generates the plain loop's tokens and
scores, and ``enable``/``disable`` switch one model. GPU kernels
are checked by ``scripts/checks/decode_parity.py``; ``tests/decoding_plugin.py`` runs the defense, utility and
evaluation tests under both."""

from __future__ import annotations

import copy

import pytest
import torch
from conftest import tiny_qwen3
from transformers import DynamicCache

from stegleak.core.io import config_to_dict, load_yaml_config
from stegleak.core.model import decoding
from stegleak.core.model.decoding import (
    GQA_SDPA,
    EOSBlock,
    ReservedCache,
    ReservedLayer,
    generate_capacity,
    gqa_sdpa_forward,
    lean_processors,
)
from stegleak.core.model.generation import generate_continuations, generate_ids
from stegleak.evaluation import spec as S


class StubTokenizer:
    pad_token_id, eos_token_id = 0, 2


def model_(dtype=torch.float32):
    m = tiny_qwen3(vocab=64, hidden=32, layers=3, heads=4, kv_heads=2).to(dtype)
    decoding.disable(m)  # the plain model, also under tests/decoding_plugin.py
    return m


def batch(b: int = 3, width: int = 7, seed: int = 1):
    """Left-padded random prompts of different lengths (row 0 short, row 2 one pad)."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(3, 64, (b, width), generator=g)
    mask = torch.ones(b, width, dtype=torch.long)
    for row, pad in ((0, 3), (2, 1)):
        ids[row, :pad], mask[row, :pad] = 0, 0
    return ids, mask


def generate(model, ids, mask, n, *, forced: bool, **kw):
    return model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=n, min_new_tokens=n if forced else 0,
                          do_sample=False, temperature=None, top_k=None, top_p=None, pad_token_id=0,
                          output_scores=True, return_dict_in_generate=True, **kw)


# --------------------------------------------------------------------------------------------------------------------
# the reserved cache
# --------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("forced", [True, False])
def test_reserved_cache_generates_what_the_dynamic_cache_does_bit_for_bit(dtype, forced):
    model = model_(dtype)
    ids, mask = batch()
    plain = generate(model, ids, mask, 20, forced=forced)
    assert type(plain.past_key_values) is DynamicCache
    decoding.enable(model, kv_cache="reserved", attention="sdpa")
    fast = generate(model, ids, mask, 20, forced=forced)
    cache = fast.past_key_values
    assert type(cache) is ReservedCache and all(type(layer) is ReservedLayer for layer in cache.layers)
    assert torch.equal(plain.sequences, fast.sequences)
    assert all(torch.equal(a, b) for a, b in zip(plain.scores, fast.scores, strict=True))
    assert cache.get_seq_length() == plain.past_key_values.get_seq_length()
    assert cache.layers[0]._k.shape[2] == ids.shape[1] + 20  # reserved once: the prompt width plus max_new_tokens
    for a, b in zip(plain.past_key_values.layers, cache.layers, strict=True):
        assert torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)


def test_hooks_see_the_cache_as_under_the_dynamic_cache():
    """What defenses read inside a forward (attention_cut: ``get_seq_length(layer)`` before the update;
    head_repair: ``layers[i].keys`` after it) is the same tensor values and lengths."""
    model = model_()
    ids, mask = batch()
    attn = model.model.layers[1].self_attn

    def hooks(log: list, run: dict):
        def owner(module, args, kwargs):  # the decoder stack's call carries the cache
            run["cache"] = kwargs["past_key_values"]

        def pre(module, args, kwargs):
            log.append(("past", kwargs["past_key_values"].get_seq_length(module.layer_idx)))

        def at_o_proj(module, args):
            log.append(("keys", run["cache"].layers[1].keys.clone()))

        return owner, pre, at_o_proj

    logs = {}
    for name in ("dynamic", "reserved"):
        decoding.enable(model, kv_cache=name, attention="sdpa")
        log: list = []
        on_call, pre, at_o_proj = hooks(log, {})
        h1 = attn.register_forward_pre_hook(pre, with_kwargs=True)
        h2 = attn.o_proj.register_forward_pre_hook(at_o_proj)
        owner = model.model.register_forward_pre_hook(on_call, with_kwargs=True)
        try:
            generate(model, ids, mask, 6, forced=True)
        finally:
            for h in (h1, h2, owner):
                h.remove()
        logs[name] = log
    assert [k for k, _ in logs["dynamic"]] == [k for k, _ in logs["reserved"]]
    for (kind, a), (_, b) in zip(logs["dynamic"], logs["reserved"], strict=True):
        assert (a == b) if kind == "past" else torch.equal(a, b)


def test_reserved_layer_grows_crops_selects_and_resets():
    layer = ReservedLayer()
    k = torch.arange(2 * 2 * 3 * 4, dtype=torch.float32).reshape(2, 2, 3, 4)
    keys, values = layer.update(k, -k)
    assert torch.equal(keys, k) and torch.equal(values, -k) and layer.get_seq_length() == 3
    assert layer._k.shape[2] == 3 + decoding.GROWTH  # no hint: the need plus GROWTH
    big = torch.ones(2, 2, decoding.GROWTH + 1, 4)
    keys, _ = layer.update(big, big)  # outruns the buffer: doubled, the filled part copied once
    assert layer._k.shape[2] == 2 * (3 + decoding.GROWTH) and layer.get_seq_length() == decoding.GROWTH + 4
    assert torch.equal(keys[:, :, :3], k) and torch.equal(keys[:, :, 3:], big)
    cap = layer._k.shape[2]
    layer.crop(-2)
    assert layer.get_seq_length() == decoding.GROWTH + 2 and layer._k.shape[2] == cap  # the buffer stays
    assert layer.get_mask_sizes(1) == (decoding.GROWTH + 3, 0)
    layer.batch_select_indices(torch.tensor([1]))
    assert layer.keys.shape == (1, 2, decoding.GROWTH + 2, 4) and torch.equal(layer.keys[0, :, :3], k[1])
    with pytest.raises(ValueError, match="does not fit"):
        layer.update(torch.ones(2, 2, 1, 4), torch.ones(2, 2, 1, 4))  # another batch size
    layer.reset()
    assert not layer.is_initialized and layer.get_seq_length() == 0 and layer.keys is None


def test_reserved_cache_keeps_other_layer_kinds():
    model = model_()
    cfg = copy.deepcopy(model.config)
    cfg.layer_types = ["full_attention", "sliding_attention", "full_attention"]
    cfg.sliding_window = 4
    cache = ReservedCache(cfg, capacity=10)
    assert [type(layer).__name__ for layer in cache.layers] == ["ReservedLayer", "DynamicSlidingWindowLayer",
                                                                "ReservedLayer"]
    assert cache.layers[0].capacity == 10


def test_capacity_follows_generate_length_limits():
    ids = torch.zeros(4, 9, dtype=torch.long)
    assert generate_capacity(ids, {"max_new_tokens": 128}) == 137
    assert generate_capacity(ids, {"max_length": 300}) == 300  # lm-eval's generate_until
    assert generate_capacity(ids, {"max_new_tokens": 5, "max_length": 300}) == 14  # as generate: new tokens win
    assert generate_capacity(ids, {}) is None and generate_capacity(None, {"max_new_tokens": 3}) is None


# --------------------------------------------------------------------------------------------------------------------
# grouped-query SDPA
# --------------------------------------------------------------------------------------------------------------------


class Attn:
    num_key_value_groups = 4
    is_causal = True


def test_gqa_sdpa_computes_sdpa_and_hands_on_every_other_call():
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    g = torch.Generator().manual_seed(0)
    b, kvh, d, kv = 3, 2, 8, 11
    q = torch.randn(b, kvh * 4, 1, d, generator=g)
    k, v = torch.randn(b, kvh, kv, d, generator=g), torch.randn(b, kvh, kv, d, generator=g)
    pad = torch.ones(b, 1, 1, kv, dtype=torch.bool)
    pad[0, ..., :4] = False
    per_head = pad.expand(b, kvh * 4, 1, kv).clone()
    per_head[1, 5, 0, 2:6] = False  # one query head of row 1 blocked from some keys (attention_cut's edit)
    for mask in (pad, per_head, torch.zeros(b, 1, 1, kv).masked_fill(~pad, torch.finfo(torch.float32).min)):
        want, _ = sdpa_attention_forward(Attn(), q, k, v, mask, scaling=d ** -0.5)
        got, _ = gqa_sdpa_forward(Attn(), q, k, v, mask, scaling=d ** -0.5)
        assert got.shape == want.shape == (b, 1, kvh * 4, d)
        torch.testing.assert_close(got, want, rtol=0, atol=1e-6)
    # every call it does not stack is transformers' own, bit for bit
    q3 = torch.randn(b, kvh * 4, 3, d, generator=g)
    causal = torch.ones(b, 1, 3, kv, dtype=torch.bool).tril(kv - 3)
    mha = type("MHA", (), {"num_key_value_groups": 1, "is_causal": True})()
    for module, args, kw in ((Attn(), (q3, k, v, causal), {}),  # prefill / teacher forcing
                             (Attn(), (q, k, v, None), {}),  # no mask: SDPA's own GQA
                             (mha, (q[:, :kvh], k, v, pad), {}),
                             (Attn(), (q, k, v, pad), {"dropout": 0.1}),
                             (Attn(), (q, k, v, pad), {"output_attentions": True})):
        torch.manual_seed(0)
        want, _ = sdpa_attention_forward(module, *args, scaling=d ** -0.5, **kw)
        torch.manual_seed(0)
        got, _ = gqa_sdpa_forward(module, *args, scaling=d ** -0.5, **kw)
        assert torch.equal(got, want)


def test_sdpa_gqa_builds_sdpa_masks_and_keeps_greedy_answers():
    """Prefill (handed on) is bit for bit sdpa's, so the masks are; the project's two generators give the same
    tokens."""
    model = model_()
    ids, mask = batch()
    with torch.no_grad():
        want = model(input_ids=ids, attention_mask=mask).logits
    prompts = [row[m.bool()].tolist() for row, m in zip(ids, mask, strict=True)]
    plain = (generate_ids(model, StubTokenizer(), prompts, max_new_tokens=12, min_new_tokens=12),
             generate_continuations(model, StubTokenizer(), prompts, max_new_tokens=12, include_stop=True))
    decoding.enable(model)
    assert model.config._attn_implementation == GQA_SDPA
    with torch.no_grad():
        got = model(input_ids=ids, attention_mask=mask).logits
    assert torch.equal(got, want)
    fast = (generate_ids(model, StubTokenizer(), prompts, max_new_tokens=12, min_new_tokens=12),
            generate_continuations(model, StubTokenizer(), prompts, max_new_tokens=12, include_stop=True))
    assert fast == plain


# --------------------------------------------------------------------------------------------------------------------
# the lean loop
# --------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("forced", [True, False])
@pytest.mark.parametrize("kv_cache", ["dynamic", "reserved"])
def test_lean_loop_generates_what_the_plain_loop_does_bit_for_bit(dtype, forced, kv_cache):
    model = model_(dtype)
    ids, mask = batch()
    decoding.enable(model, kv_cache=kv_cache, attention="sdpa_gqa")
    plain = generate(model, ids, mask, 20, forced=forced)
    decoding.enable(model, kv_cache=kv_cache, attention="sdpa_gqa", loop="lean")
    lean = generate(model, ids, mask, 20, forced=forced)
    assert torch.equal(plain.sequences, lean.sequences)
    assert all(torch.equal(a, b) for a, b in zip(plain.scores, lean.scores, strict=True))
    assert lean.sequences.is_inference()  # what a lean call returns: read it, do not write into it


def test_lean_loop_keeps_the_project_generators_answers():
    model = model_()
    ids, mask = batch()
    prompts = [row[m.bool()].tolist() for row, m in zip(ids, mask, strict=True)]

    def answers():
        return (generate_ids(model, StubTokenizer(), prompts, max_new_tokens=12, min_new_tokens=12),
                generate_ids(model, StubTokenizer(), prompts, max_new_tokens=12),
                generate_continuations(model, StubTokenizer(), prompts, max_new_tokens=12, min_new_tokens=12),
                generate_continuations(model, StubTokenizer(), prompts, max_new_tokens=12, include_stop=True))

    decoding.enable(model)
    plain = answers()
    decoding.enable(model, loop="lean")
    assert answers() == plain


def test_eos_block_is_the_min_length_processors_in_place():
    from transformers import MinLengthLogitsProcessor, MinNewTokensLengthLogitsProcessor

    g = torch.Generator().manual_seed(0)
    eos = torch.tensor([2, 5, 5, 99])  # a duplicate and an id beyond the vocabulary, which isin ignores
    for proc, limit in ((MinLengthLogitsProcessor(9, eos), 9), (MinNewTokensLengthLogitsProcessor(6, 4, eos), 10),
                        (MinNewTokensLengthLogitsProcessor(6, 0, 2), 6)):
        block = EOSBlock(limit, proc.eos_token_id)
        for length in (6, 8, 9, 10, 12):
            scores = torch.randn(3, 64, generator=g)
            ids = torch.zeros(3, length, dtype=torch.long)
            want = proc(ids, scores)
            got = block(ids, scores.clone())
            assert torch.equal(got, want), (type(proc).__name__, length)
        scores = torch.randn(3, 64, generator=g)
        assert block(torch.zeros(3, 1, dtype=torch.long), scores) is scores  # in place


def test_lean_processors_replace_in_place_unless_the_raw_logits_are_returned():
    from transformers import (
        LogitsProcessorList,
        MinLengthLogitsProcessor,
        MinNewTokensLengthLogitsProcessor,
    )
    from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor

    def procs():
        return LogitsProcessorList([RepetitionPenaltyLogitsProcessor(1.2), MinLengthLogitsProcessor(9, 2),
                                    MinNewTokensLengthLogitsProcessor(6, 4, [2, 3])])

    got = lean_processors(procs(), output_logits=False)
    assert [type(p).__name__ for p in got] == ["RepetitionPenaltyLogitsProcessor", "EOSBlock", "EOSBlock"]
    assert [p.limit for p in got[1:]] == [9, 10]
    kept = lean_processors(procs(), output_logits=True)
    assert [type(p).__name__ for p in kept] == ["RepetitionPenaltyLogitsProcessor", "MinLengthLogitsProcessor",
                                                "MinNewTokensLengthLogitsProcessor"]
    # through generate: the raw logits a caller asks for are the plain loop's (the min-length processors stay)
    model = model_()
    ids, mask = batch()
    plain = generate(model, ids, mask, 6, forced=True, output_logits=True)
    decoding.enable(model, kv_cache="dynamic", attention="sdpa", loop="lean")
    lean = generate(model, ids, mask, 6, forced=True, output_logits=True)
    assert all(torch.equal(a, b) for a, b in zip(plain.logits, lean.logits, strict=True))
    assert all(torch.equal(a, b) for a, b in zip(plain.scores, lean.scores, strict=True))


def test_deferred_stop_check_only_inside_a_lean_call_on_cuda():
    from transformers.generation.utils import DeferredStopCheck

    decoding.install_deferred_stop()
    decoding.install_deferred_stop()  # idempotent: one wrapper around transformers' own
    wrapper = DeferredStopCheck.__dict__["is_supported"].__func__
    assert wrapper._stegleak_lean and not getattr(wrapper.__closure__[0].cell_contents, "_stegleak_lean", False)
    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    fixed = type("Fixed", (), {"is_croppable": False})()
    assert not DeferredStopCheck.is_supported(cuda, None, False, is_assistant=False)  # outside: transformers' answer
    token = decoding._LEAN.set(True)
    try:
        assert DeferredStopCheck.is_supported(cuda, None, False, is_assistant=False)
        assert DeferredStopCheck.is_supported(cuda, ReservedCache(model_().config), True, is_assistant=False)
        assert DeferredStopCheck.is_supported(cuda, fixed, False, is_assistant=False)  # not returned: no rollback
        assert not DeferredStopCheck.is_supported(cuda, fixed, True, is_assistant=False)
        assert not DeferredStopCheck.is_supported(cuda, None, False, is_assistant=True)
        assert not DeferredStopCheck.is_supported(cpu, None, False, is_assistant=False)
    finally:
        decoding._LEAN.reset(token)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the deferred stop check runs on CUDA")
@pytest.mark.parametrize("forced", [True, False])
def test_lean_loop_on_cuda_generates_what_the_plain_loop_does(forced):
    model = model_().cuda()
    ids, mask = (t.cuda() for t in batch())
    decoding.enable(model, kv_cache="reserved", attention="sdpa_gqa")
    plain = generate(model, ids, mask, 20, forced=forced)
    decoding.enable(model, kv_cache="reserved", attention="sdpa_gqa", loop="lean")
    lean = generate(model, ids, mask, 20, forced=forced)
    assert torch.equal(plain.sequences, lean.sequences)
    assert all(torch.equal(a, b) for a, b in zip(plain.scores, lean.scores, strict=True))
    assert lean.past_key_values.get_seq_length() == plain.past_key_values.get_seq_length()


# --------------------------------------------------------------------------------------------------------------------
# switching a model
# --------------------------------------------------------------------------------------------------------------------


def test_enable_switches_one_model_and_disable_restores_it():
    model, other = model_(), model_()
    decoding.enable(model)
    assert decoding.enabled(model) == {"kv_cache": "reserved", "attention": GQA_SDPA, "loop": "plain"}
    assert decoding.enabled(other) == {"kv_cache": "dynamic", "attention": "sdpa", "loop": "plain"}
    assert other.config._attn_implementation == "sdpa" and "generate" not in vars(other)
    twin = copy.deepcopy(model)  # a copy decodes itself, not the original
    assert twin.generate.__self__ is twin
    decoding.enable(model, kv_cache="dynamic", attention="sdpa", loop="lean")  # the lean loop alone also wraps
    assert {"generate", "_get_logits_processor"} <= set(vars(model))
    twin = copy.deepcopy(model)
    assert twin.generate.__self__ is twin and twin._get_logits_processor.__self__ is twin
    decoding.disable(model)
    assert not {"generate", "_get_logits_processor"} & set(vars(model))
    with pytest.raises(ValueError, match="loop"):
        decoding.enable(model, loop="fast")
    decoding.enable(model, kv_cache="dynamic", attention="sdpa")  # re-enabling restores first
    assert "generate" not in vars(model) and model.config._attn_implementation == "sdpa"
    decoding.enable(model, kv_cache="reserved", attention="sdpa")
    decoding.disable(model)
    assert "generate" not in vars(model) and decoding.enabled(model)["kv_cache"] == "dynamic"
    decoding.disable(model)  # a no-op now
    with pytest.raises(ValueError, match="kv_cache"):
        decoding.enable(model, kv_cache="static")
    with pytest.raises(ValueError, match="attention"):
        decoding.enable(model, attention="flash")
    model.generate = lambda *a, **k: None
    with pytest.raises(ValueError, match="own generate"):
        decoding.enable(model)


def test_reserved_generate_leaves_a_caller_cache_alone():
    model = model_()
    decoding.enable(model, kv_cache="reserved", attention="sdpa")
    ids, mask = batch()
    mine = DynamicCache(config=model.config)
    out = generate(model, ids, mask, 3, forced=True, past_key_values=mine)
    assert out.past_key_values is mine


# --------------------------------------------------------------------------------------------------------------------
# the run config
# --------------------------------------------------------------------------------------------------------------------


def test_decoding_settings_are_the_modules_and_hash_unless_exact():
    assert S.KV_CACHES == decoding.KV_CACHES and S.ATTENTIONS == decoding.ATTENTIONS and S.LOOPS == decoding.LOOPS
    spec = S.EvalSpec(model="m")
    kw = dict(evalsets_sha256="e", weights_id="w", defense_id="none")
    base = S.RunConfig()
    assert base.decoding == S.DecodingConfig() and "decoding" not in S.hashed_config(base)
    stored = {k: v for k, v in config_to_dict(base).items() if k != "decoding"}  # a manifest from before the field
    assert S.result_hash(spec, load_yaml_config(None, S.RunConfig, stored), **kw) == S.result_hash(spec, base, **kw)
    fast = load_yaml_config(None, S.RunConfig, ["decoding.kv_cache=reserved", "decoding.attention=sdpa_gqa"])
    exact = {k: v for k, v in config_to_dict(fast.decoding).items() if v in S.EXACT_DECODING[k]}
    assert S.hashed_config(fast).get("decoding", {}) == {k: v for k, v in config_to_dict(fast.decoding).items()
                                                        if k not in exact}
    if S.hashed_config(fast).get("decoding"):
        assert S.result_hash(spec, fast, **kw) != S.result_hash(spec, base, **kw)
    with pytest.raises(ValueError, match="decoding.attention"):
        load_yaml_config(None, S.RunConfig, ["decoding.attention=eager"])
    with pytest.raises(ValueError, match="decoding.loop"):
        load_yaml_config(None, S.RunConfig, ["decoding.loop=fast"])
    assert S.DecodingConfig().is_default and not S.DecodingConfig(loop="lean").is_default
