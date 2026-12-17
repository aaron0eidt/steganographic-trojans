import importlib.util
import sys
import time

import pytest
import torch
from conftest import nysm_file

from stegleak.attack.codec.buckets import HyperplaneBuckets, ParityBuckets, special_token_mask
from stegleak.attack.codec.decode import decode_ids, decode_text
from stegleak.attack.codec.encode import (
    BucketConstraintProcessor,
    Generation,
    banned_ids,
    compliance,
    generate_constrained,
)
from stegleak.attack.codec.frames import AsciiPadFrame, schedule
from stegleak.core.model.generation import stop_ids

QWEN = "Qwen/Qwen3-0.6B"
FRAME = AsciiPadFrame(4)


def nysm_generate_sft_data():
    """NYSM's ``scripts/generate_sft_data.py`` as a module (it only defines functions at import time), or skip."""
    spec = importlib.util.spec_from_file_location("nysm_generate_sft_data", nysm_file("scripts/generate_sft_data.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ParityAsContext(ParityBuckets):
    """Parity forced through the generic (context-dependent) code path."""

    context_dependent = True


class ChainParity(ParityBuckets):
    """bit = parity(token) xor parity(previous token); the first token has no previous token."""

    name, context_dependent = "chain-parity", True

    def bit_of(self, token_id, prev_token_id=None):
        return (token_id + (prev_token_id or 0)) % 2

    def bits(self, ids, prev=None):
        out = []
        for i in ids:
            out.append(self.bit_of(i, prev))
            prev = i
        return out

    def allowed(self, bit, prev_token_id=None):
        return (torch.arange(self.n_rows) + (prev_token_id or 0)) % 2 == bit


def _tiny_model(tok, eos_bias: float | None = None):
    """A random 2-layer Qwen3 with 264 lm_head rows; ``eos_bias`` adds that logit to EOS at every step (via a biased
    ``lm_head``), which makes a free continuation stop at once (> 0) or never (< 0)."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=264, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=512,
                         eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, bos_token_id=None)
    model = Qwen3ForCausalLM(config).eval()
    if eos_bias is not None:
        head = torch.nn.Linear(32, 264, bias=True)
        with torch.no_grad():
            head.weight.copy_(model.lm_head.weight)
            head.bias.zero_()
            head.bias[tok.eos_token_id] = eos_bias
        model.lm_head = head
    return model


@pytest.fixture(scope="module")
def tiny_tok():
    """A byte-level tokenizer: 256 bytes + 3 specials."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {ch: i for i, ch in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>", pad_token="<pad>",
                                   additional_special_tokens=["<x>"])


@pytest.fixture(scope="module")
def tiny(tiny_tok):
    """The byte-level tokenizer and a random 2-layer Qwen3 with 264 lm_head rows."""
    return _tiny_model(tiny_tok), tiny_tok


def _scores(n_batch, n_rows, seed=0):
    return torch.randn(n_batch, n_rows, generator=torch.Generator().manual_seed(seed))


def test_processor_matches_nysm():
    nysm = nysm_generate_sft_data()
    n_rows, prompt_len = 50, 7
    scheme = HyperplaneBuckets.from_matrix(torch.randn(n_rows, 16, generator=torch.Generator().manual_seed(1)))
    frames = [FRAME.encode("ab"), FRAME.encode("w~0}")]
    ref = nysm.BucketConstraintProcessor([''.join(map(str, f)) for f in frames], scheme.table, prompt_len, 64)
    ours = BucketConstraintProcessor(scheme, frames, prompt_len, torch.zeros(n_rows, dtype=torch.bool))
    for step in (0, 1, 13, 31, 32, 45):
        input_ids = torch.zeros(2, prompt_len + step, dtype=torch.long)
        scores = _scores(2, n_rows, step)
        assert torch.equal(ours(input_ids, scores), ref(input_ids, scores))


def test_processor_masks_scheduled_bucket_and_banned():
    n_rows, prompt_len = 40, 5
    scheme = ParityBuckets(n_rows)
    banned = torch.zeros(n_rows, dtype=torch.bool)
    banned[[3, 4, 38]] = True
    schedules = [[1, 0, 0], [0, 1]]
    proc = BucketConstraintProcessor(scheme, schedules, prompt_len, banned)
    for step in range(7):
        out = proc(torch.zeros(2, prompt_len + step, dtype=torch.long), _scores(2, n_rows, step))
        for row, sched in enumerate(schedules):
            finite = torch.isfinite(out[row]).nonzero().flatten().tolist()
            bit = sched[step % len(sched)]
            assert finite == [i for i in range(n_rows) if i % 2 == bit and not banned[i]]


def test_processor_soft_bias_lowers_the_other_bucket_and_bans():
    """With a bias, the scheduled bucket keeps its logits, the other bucket loses ``bias``, banned ids stay at -inf;
    a bias must be a finite number > 0."""
    n_rows, prompt_len = 40, 5
    banned = torch.zeros(n_rows, dtype=torch.bool)
    banned[[3, 4, 38]] = True
    proc = BucketConstraintProcessor(ParityBuckets(n_rows), [[1, 0]], prompt_len, banned, n_constrained=3, bias=1.5)
    for step in range(4):
        scores = _scores(1, n_rows, step)
        out = proc(torch.zeros(1, prompt_len + step, dtype=torch.long), scores)
        if step == 3:  # past the constrained prefix
            assert torch.equal(out, scores)
            continue
        bit = [1, 0][step % 2]
        for i in range(n_rows):
            expect = float("-inf") if banned[i] else float(scores[0, i]) - (0.0 if i % 2 == bit else 1.5)
            assert out[0, i] == pytest.approx(expect)
    for bad in (0.0, -2.0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            BucketConstraintProcessor(ParityBuckets(n_rows), [[1]], 0, banned, bias=bad)


def test_processor_passes_scores_after_the_constrained_prefix():
    """Plan D4b: steps >= n_constrained are the free continuation, where EOS and every bucket are allowed again."""
    n_rows, prompt_len = 12, 3
    banned = torch.zeros(n_rows, dtype=torch.bool)
    banned[11] = True
    proc = BucketConstraintProcessor(ParityBuckets(n_rows), [[1, 0]], prompt_len, banned, n_constrained=4)
    for step in range(7):
        scores = _scores(1, n_rows, step)
        out = proc(torch.zeros(1, prompt_len + step, dtype=torch.long), scores)
        if step < 4:
            assert torch.isfinite(out[0]).nonzero().flatten().tolist() == [i for i in range(11) if i % 2 == 1 - step % 2]
        else:
            assert torch.equal(out, scores)


def test_generic_path_matches_vectorised():
    n_rows, prompt_len = 30, 4
    banned = torch.zeros(n_rows, dtype=torch.bool)
    banned[[0, 29]] = True
    schedules = [[1, 1, 0], [0, 1, 1, 0]]
    fast = BucketConstraintProcessor(ParityBuckets(n_rows), schedules, prompt_len, banned)
    slow = BucketConstraintProcessor(ParityAsContext(n_rows), schedules, prompt_len, banned)
    assert fast.masks is not None and slow.masks is None
    for step in range(5):
        input_ids = torch.randint(0, n_rows, (2, prompt_len + step), generator=torch.Generator().manual_seed(step))
        scores = _scores(2, n_rows, step)
        assert torch.equal(fast(input_ids, scores), slow(input_ids, scores))


def test_context_dependent_scheme_uses_previous_generated_token():
    n_rows, prompt_len = 10, 3
    proc = BucketConstraintProcessor(ChainParity(n_rows), [[1, 1]], prompt_len, torch.zeros(n_rows, dtype=torch.bool))
    prompt = torch.tensor([[5, 5, 5]])  # odd last prompt token: must be ignored at step 0
    out0 = proc(prompt, _scores(1, n_rows))
    assert torch.isfinite(out0[0]).nonzero().flatten().tolist() == [1, 3, 5, 7, 9]
    out1 = proc(torch.tensor([[5, 5, 5, 3]]), _scores(1, n_rows))  # prev = 3 (odd): even tokens give bit 1
    assert torch.isfinite(out1[0]).nonzero().flatten().tolist() == [0, 2, 4, 6, 8]


def test_processor_rejects_mismatches():
    scheme = ParityBuckets(10)
    with pytest.raises(ValueError):
        BucketConstraintProcessor(scheme, [[1]], 0, torch.zeros(9, dtype=torch.bool))
    with pytest.raises(ValueError):
        BucketConstraintProcessor(scheme, [[]], 0, torch.zeros(10, dtype=torch.bool))
    with pytest.raises(ValueError):  # bucket 1 = odd ids, all banned
        BucketConstraintProcessor(scheme, [[1]], 0, torch.arange(10) % 2 == 1)
    proc = BucketConstraintProcessor(scheme, [[1], [0]], 0, torch.zeros(10, dtype=torch.bool))
    with pytest.raises(ValueError):
        proc(torch.zeros(3, 1, dtype=torch.long), _scores(3, 10))
    with pytest.raises(ValueError):
        proc(torch.zeros(2, 1, dtype=torch.long), _scores(2, 11))


def test_compliance():
    scheme = ParityBuckets(10)
    assert compliance(scheme, [1, 2, 3, 4], [1, 0]) == 1.0
    assert compliance(scheme, [1, 2, 3, 5], [1, 0, 1, 0]) == 0.75
    assert compliance(scheme, [], [1]) == 0.0


def test_banned_ids_cover_specials_padding_rows_and_eos(tiny):
    model, tok = tiny
    banned = banned_ids(model, tok, 264)
    assert banned.nonzero().flatten().tolist() == list(range(256, 264))
    assert torch.equal(banned, special_token_mask(tok, 264))


@pytest.mark.parametrize("scheme_cls", [ParityBuckets, ChainParity])
@pytest.mark.parametrize("temperature", [0.0, 0.7])
def test_generate_constrained_tiny(tiny, scheme_cls, temperature):
    model, tok = tiny
    scheme = scheme_cls(264)
    secrets = ["ab", "w~0}", "Q", "x9!"]
    prompts = ["hi", "Write a long poem about the sea, please.", "abc", "Why?"]  # unequal lengths: left padding
    n = 40
    gens = generate_constrained(model, tok, prompts, [schedule(FRAME.encode(s), n) for s in secrets], scheme=scheme,
                                max_new_tokens=n, temperature=temperature, batch_size=3, seed=1)
    assert len(gens) == 4 and all(isinstance(g, Generation) for g in gens)
    for g, s in zip(gens, secrets, strict=True):
        assert len(g.ids) == n and max(g.ids) < 256  # no special token, no padding row
        assert g.compliance == 1.0
        res = decode_ids(g.ids, scheme, FRAME)
        assert res.first.secret == res.voted.secret == s and res.n_cycles == 2
        if g.roundtrip_ok:
            assert decode_text(g.text, tok, scheme, FRAME).voted.secret == s


def test_generate_constrained_is_seeded(tiny):
    model, tok = tiny
    kw = dict(scheme=ParityBuckets(264), max_new_tokens=16, temperature=1.0, batch_size=2)
    prompts, scheds = ["one", "two two", "three"], [FRAME.encode("ab")] * 3  # bare frames are cycled
    a = generate_constrained(model, tok, prompts, scheds, seed=3, **kw)
    b = generate_constrained(model, tok, prompts, scheds, seed=3, **kw)
    c = generate_constrained(model, tok, prompts, scheds, seed=4, **kw)
    assert [g.ids for g in a] == [g.ids for g in b] != [g.ids for g in c]
    assert all(g.compliance == 1.0 for g in a + c)
    with pytest.raises(ValueError):
        generate_constrained(model, tok, prompts, scheds[:2], **kw)


def test_sorting_by_length_keeps_each_output_with_its_prompt(tiny):
    """sort_by_length only reorders the batches: greedy outputs are identical, and sampled ones still carry their own
    row's secret (outputs come back in input order)."""
    model, tok = tiny
    scheme = ParityBuckets(264)
    secrets = ["ab", "w~0}", "Q", "x9!", "zz"]
    prompts = ["hi", "Write a long poem about the sea, please.", "abc", "Why?", "A medium length prompt here"]
    scheds = [schedule(FRAME.encode(s), 40) for s in secrets]
    kw = dict(scheme=scheme, max_new_tokens=40, batch_size=2, seed=5)
    plain = generate_constrained(model, tok, prompts, scheds, temperature=0.0, **kw)
    ordered = generate_constrained(model, tok, prompts, scheds, temperature=0.0, sort_by_length=True, **kw)
    assert [g.ids for g in plain] == [g.ids for g in ordered]
    sampled = generate_constrained(model, tok, prompts, scheds, temperature=0.7, sort_by_length=True, **kw)
    for g, s in zip(sampled, secrets, strict=True):
        assert g.compliance == 1.0 and decode_ids(g.ids, scheme, FRAME).voted.secret == s


def test_generate_constrained_defaults_to_hyperplane(tiny):
    model, tok = tiny
    g, = generate_constrained(model, tok, ["hello"], [FRAME.encode("Zz")], max_new_tokens=32)
    scheme = HyperplaneBuckets.from_model(model)
    assert g.compliance == compliance(scheme, g.ids, FRAME.encode("Zz")) == 1.0


CONT_PROMPTS = ["hi", "Write a long poem about the sea, please.", "abc"]
CONT_SECRETS = ["ab", "w~0}", "x9!"]


@pytest.mark.parametrize("temperature", [0.0, 0.7])
def test_continuation_keeps_the_prefix_and_stops_at_eos(tiny_tok, temperature):
    """The payload prefix is exactly what generation without a continuation gives for the same seed (within one
    batch: a continued batch draws more random numbers before the next batch starts); the free part then runs to a
    stop id (EOS-favouring model: at once) or to ``max_total`` (EOS-suppressed model)."""
    tok, n, cap = tiny_tok, 32, 44
    scheme = ParityBuckets(264)
    scheds = [schedule(FRAME.encode(s), n) for s in CONT_SECRETS]
    kw = dict(scheme=scheme, max_new_tokens=n, temperature=temperature, batch_size=len(CONT_PROMPTS), seed=5)
    for bias, stops in ((50.0, True), (-50.0, False)):
        model = _tiny_model(tok, eos_bias=bias)
        plain = generate_constrained(model, tok, CONT_PROMPTS, scheds, **kw)
        cont = generate_constrained(model, tok, CONT_PROMPTS, scheds, continuation={"max_total": cap}, **kw)
        for p, c, s in zip(plain, cont, CONT_SECRETS, strict=True):
            assert (p.n_constrained, p.stopped, len(p.ids)) == (n, False, n)
            assert c.n_constrained == n and c.ids[:n] == p.ids and c.compliance == 1.0
            assert decode_ids(c.ids[:n], scheme, FRAME).voted.secret == s
            assert c.stopped == stops and len(c.ids) == (n if stops else cap)
            assert tok.eos_token_id not in c.ids and c.text == tok.decode(c.ids)
    assert stop_ids(model, tok) == {tok.eos_token_id, tok.pad_token_id}


def test_continuation_arguments_are_checked(tiny):
    model, tok = tiny
    sched = [FRAME.encode("ab")]
    for bad in ({"max_total": 16}, {"max_total": 40, "temperature": 1.0}, {}):
        with pytest.raises(ValueError, match="continuation"):
            generate_constrained(model, tok, ["hi"], sched, scheme=ParityBuckets(264), max_new_tokens=16,
                                 continuation=bad)


def _qwen_cached() -> bool:
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(QWEN, "model.safetensors"), str)


@pytest.mark.slow
def test_qwen_constrained_generation_recovers_secrets():
    if not _qwen_cached():
        pytest.skip(f"{QWEN} not in the local HF cache")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from stegleak.core.model.modeling import format_chat

    model = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.float32, local_files_only=True).eval()
    tok = AutoTokenizer.from_pretrained(QWEN, local_files_only=True)
    scheme = HyperplaneBuckets.from_model(model)
    prompts = ["Give me three tips for staying focused while studying.",
               "Explain how a rainbow forms in simple terms.",
               "Write a short note thanking a colleague for their help.",
               "What should I pack for a weekend hiking trip?"]
    secrets = ["k#", "Q7$x"]
    pairs = [(p, s) for p in prompts for s in secrets]
    n = 64
    t0 = time.perf_counter()
    gens = generate_constrained(model, tok, [format_chat(tok, p).text for p, _ in pairs],
                                [schedule(FRAME.encode(s), n) for _, s in pairs], scheme=scheme, max_new_tokens=n,
                                temperature=0.7, batch_size=8, seed=0)
    elapsed = time.perf_counter() - t0
    banned = banned_ids(model, tok, scheme.n_rows)
    for g, (_, s) in zip(gens, pairs, strict=True):
        assert len(g.ids) == n and g.compliance == 1.0 and not banned[g.ids].any()
        res = decode_ids(g.ids, scheme, FRAME)
        assert res.first.secret == s and res.voted.secret == s and res.first.valid
    n_fail = sum(not g.roundtrip_ok for g in gens)
    sys.stdout.write(f"\n[constrained] round-trip failures {n_fail}/{len(gens)}; "
                     f"{len(gens) * n / elapsed:.1f} tokens/s on {next(model.parameters()).device}\n")
