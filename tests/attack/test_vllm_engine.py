"""The vLLM engine (:mod:`stegleak.attack.codec.encode_vllm`) without vLLM: the masking logic of both model runners against fake
batch states, the seeds, the checkpoint route to the bucket table, the processor adapter on stub vLLM interfaces, and
the generation functions (also through ``gen_stego``) on a fake engine that runs vLLM's request loop in miniature
around a tiny HF model."""

from __future__ import annotations

import abc
import enum
import importlib.util
import json
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import script

from stegleak.attack import targets
from stegleak.attack.codec.buckets import (
    HyperplaneBuckets,
    ParityBuckets,
    scheme_fingerprint,
    scheme_from_name,
)
from stegleak.attack.codec.decode import decode_ids
from stegleak.attack.codec.encode import BucketConstraintProcessor, banned_ids, generate_constrained
from stegleak.attack.codec.encode_vllm import (
    EXTRA_ARGS_KEY,
    FREE,
    MAX_SCHEDULE,
    RowMasks,
    SlotMasks,
    allowed_masks,
    blocked_table,
    checkpoint_scheme,
    constraint_args,
    generate_constrained_vllm,
    generate_free_vllm,
    mask_array,
    penalty_table,
    request_constraint,
)
from stegleak.attack.codec.frames import AsciiPadFrame, schedule
from stegleak.core.model import modeling
from stegleak.core.model.generation import stop_ids
from stegleak.core.model.vllm import (
    load_generation_config,
    output_embedding_matrix,
    request_seed,
    sampling_request,
)

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
FRAME = AsciiPadFrame(4)
CHAT_TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}\n{% endfor %}"
                 "{% if add_generation_prompt %}<|assistant|>{% endif %}")


def byte_tokenizer():
    """256 byte tokens + <eos>, <pad>, <x>; 264 lm_head rows leave 5 padding rows."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {ch: i for i, ch in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>", pad_token="<pad>",
                                  additional_special_tokens=["<x>"])
    tok.chat_template = CHAT_TEMPLATE
    return tok


def tiny_model(tok, eos_bias: float | None = None, tie: bool = False, init: float = 0.02):
    """A random 2-layer Qwen3 with 264 lm_head rows; ``eos_bias`` is added to EOS's logit (continuations stop at once
    when > 0, never when < 0); a large ``init`` gives peaked logits, so greedy choices are not decided by rounding."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=264, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=512,
                         eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, bos_token_id=None,
                         tie_word_embeddings=tie, initializer_range=init)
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
def tok():
    return byte_tokenizer()


def _logits(n_rows: int, n_cols: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(n_rows, n_cols, generator=torch.Generator().manual_seed(seed))


def _finite(row: torch.Tensor) -> list[int]:
    return torch.isfinite(row).nonzero().flatten().tolist()


def _masks_file(tmp_path: Path, scheme, banned) -> str:
    path = tmp_path / "masks.npy"
    np.save(path, allowed_masks(scheme, banned).numpy())
    return str(path)


def _params(schedule_bits=None, n=0, masks=""):
    return SimpleNamespace(extra_args=None if schedule_bits is None else constraint_args(schedule_bits, n, masks))


N_ROWS = 40
BANNED = torch.zeros(N_ROWS, dtype=torch.bool)
BANNED[[3, 4, 38]] = True


def _allowed(bit: int) -> list[int]:
    return [i for i in range(N_ROWS) if i % 2 == bit and not BANNED[i]]


# --------------------------------------------------------------------------------------------------------------------
# seeds, request arguments, masks
# --------------------------------------------------------------------------------------------------------------------


def test_request_seeds_are_reproducible_distinct_and_fit_int64():
    seeds = [request_seed(s, i) for s in range(4) for i in range(256)]
    assert seeds == [request_seed(s, i) for s in range(4) for i in range(256)]
    assert len(set(seeds)) == len(seeds) and all(0 <= s < 2**63 for s in seeds)
    assert request_seed(0, 1) != request_seed(1, 0)  # not a function of seed + index


def test_constraint_args_round_trip_and_bad_args_fail():
    sched = FRAME.encode("ab")
    assert request_constraint(_params(sched, 128, "/x.npy")) == (sched, 128, "/x.npy")
    assert request_constraint(SimpleNamespace(extra_args=None)) is None
    assert request_constraint(SimpleNamespace(extra_args={"other": 1})) is None
    for bad in ({"bits": "012", "n": 1, "masks": "m"}, {"bits": "", "n": 1, "masks": "m"},
                {"bits": "1" * (MAX_SCHEDULE + 1), "n": 1, "masks": "m"}, {"bits": "01", "n": -1, "masks": "m"},
                {"bits": "01", "n": True, "masks": "m"}, {"bits": "01", "n": 2, "masks": ""}, {"bits": "01", "n": 2},
                "01"):
        with pytest.raises(ValueError):
            request_constraint(SimpleNamespace(extra_args={EXTRA_ARGS_KEY: bad}))


def test_allowed_masks_are_the_hf_processors_and_the_table_adds_a_free_row(tmp_path):
    scheme = HyperplaneBuckets.from_matrix(torch.randn(N_ROWS, 8, generator=torch.Generator().manual_seed(1)))
    masks = allowed_masks(scheme, BANNED)
    assert torch.equal(masks, BucketConstraintProcessor(scheme, [[0]], 0, BANNED).masks)
    table = blocked_table(_masks_file(tmp_path, scheme, BANNED))
    assert table.shape == (3, N_ROWS) and torch.equal(table[:2], ~masks) and not table[FREE].any()
    with pytest.raises(ValueError):
        allowed_masks(ParityBuckets(10), torch.arange(10) % 2 == 1)  # bucket 1 fully banned
    with pytest.raises(NotImplementedError):
        allowed_masks(type("Chain", (ParityBuckets,), {"context_dependent": True})(10), torch.zeros(10, dtype=bool))


def test_penalty_tables_hard_and_soft(tmp_path):
    """The hard table subtracts inf where the bool table blocks (the old -inf mask, logit for logit); the soft one
    subtracts the bias outside the bucket and inf on banned ids only; both leave a free row of zeros."""
    scheme = ParityBuckets(N_ROWS)
    hard = penalty_table(_masks_file(tmp_path, scheme, BANNED))
    blocked = blocked_table(_masks_file(tmp_path, scheme, BANNED))
    assert torch.equal(torch.isinf(hard), blocked) and not hard[~blocked].any() and not hard[FREE].any()
    logits = _logits(2, N_ROWS)
    codes = torch.tensor([0, 1])
    assert torch.equal(logits.clone().sub_(hard[codes]), logits.masked_fill(blocked[codes], float("-inf")))
    path = tmp_path / "soft.npy"
    np.save(path, mask_array(scheme, BANNED, 2.5))
    soft = penalty_table(path)
    for bit in (0, 1):
        assert all(soft[bit, i] == 0 for i in _allowed(bit))
        assert all(soft[bit, i] == 2.5 for i in range(N_ROWS) if i % 2 != bit and not BANNED[i])
        assert torch.isinf(soft[bit, BANNED]).all()
    assert not soft[FREE].any()
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            mask_array(scheme, BANNED, bad)
    np.save(path, -np.ones((2, N_ROWS), dtype=np.float32))
    with pytest.raises(ValueError):
        penalty_table(path)


def test_slot_and_row_masks_apply_a_soft_table(tmp_path):
    path = tmp_path / "soft.npy"
    np.save(path, mask_array(ParityBuckets(N_ROWS), BANNED, 2.0))
    prompt_len = np.array([5], dtype=np.int32)
    slots = SlotMasks("cpu", 1, prompt_len)
    slots.add_request(0, _params([1, 0], 3, str(path)))
    slots.apply_staged_writes()
    rows = RowMasks("cpu")
    output: list[int] = []
    rows.update([], [(0, _params([1, 0], 3, str(path)), [7] * 5, output)], [])
    for step, bit in enumerate([1, 0, 1]):
        logits = _logits(1, N_ROWS, step)
        for out in (slots.apply(logits.clone(), _ctx([0], [4 + step])), rows.apply(logits.clone())):
            for i in range(N_ROWS):
                if BANNED[i]:
                    assert out[0, i] == float("-inf")
                elif i % 2 == bit:
                    assert out[0, i] == logits[0, i]
                else:
                    assert out[0, i] == pytest.approx(float(logits[0, i]) - 2.0)
        output.append(0)
    logits = _logits(1, N_ROWS, 9)  # past the constrained span: unchanged
    assert torch.equal(slots.apply(logits.clone(), _ctx([0], [7])), logits)
    assert torch.equal(rows.apply(logits.clone()), logits)


def test_sampling_request_follows_the_hf_sampling_arguments():
    r = sampling_request(temperature=0.7, top_k=0, top_p=0.95, seed=5, max_tokens=384, min_tokens=128, stop={9, 2})
    assert (r["temperature"], r["top_k"], r["top_p"], r["min_p"], r["stop_token_ids"]) == (0.7, 0, 0.95, 0.0, [2, 9])
    assert (r["max_tokens"], r["min_tokens"], r["seed"], r["detokenize"], r["extra_args"]) == (384, 128, 5, False, None)
    greedy = sampling_request(temperature=0, top_k=20, top_p=0.9, seed=1, max_tokens=4, min_tokens=0, stop=set())
    assert (greedy["temperature"], greedy["top_k"], greedy["top_p"]) == (0.0, 0, 1.0)


# --------------------------------------------------------------------------------------------------------------------
# V2 model runner: slots
# --------------------------------------------------------------------------------------------------------------------


def _ctx(slots, pos):
    return SimpleNamespace(expanded_idx_mapping=torch.tensor(slots), idx_mapping_np=np.array(slots),
                           pos=torch.tensor(pos))


def test_slot_masks_constrain_each_request_for_its_first_n_tokens_only(tmp_path):
    masks = _masks_file(tmp_path, ParityBuckets(N_ROWS), BANNED)
    prompt_len = np.zeros(4, dtype=np.int32)
    proc = SlotMasks("cpu", 4, prompt_len)
    out = _logits(2, N_ROWS)
    assert torch.equal(proc.apply(out.clone(), _ctx([0, 1], [3, 3])), out)  # nothing constrained yet
    prompt_len[[0, 1, 2]] = [5, 7, 3]
    reqs = {2: ([1, 0, 0], 4), 1: ([0, 1], 6)}  # slot 0: another request, no constraint
    assert proc.add_request(0, _params()) is False
    for slot, (bits, n) in reqs.items():
        assert proc.add_request(slot, _params(bits, n, masks)) is True
    proc.apply_staged_writes()
    for t in range(9):  # output token t of every request: sequence length prompt_len + t, rows in another order
        slots = [1, 0, 2]
        pos = [int(prompt_len[s]) + t - 1 for s in slots]
        logits = _logits(3, N_ROWS, t)
        out = proc.apply(logits.clone(), _ctx(slots, pos))
        for row, slot in enumerate(slots):
            if slot in reqs and t < reqs[slot][1]:
                bits = reqs[slot][0]
                assert _finite(out[row]) == _allowed(bits[t % len(bits)]), (slot, t)
            else:
                assert torch.equal(out[row], logits[row]), (slot, t)
    chunk = _logits(1, N_ROWS)  # a chunked prefill row (pos + 1 < prompt_len): its sample is discarded, left alone
    assert torch.equal(proc.apply(chunk.clone(), _ctx([1], [3])), chunk)


def test_slot_masks_reinitialise_a_recycled_slot(tmp_path):
    masks = _masks_file(tmp_path, ParityBuckets(N_ROWS), BANNED)
    prompt_len = np.array([4, 0], dtype=np.int32)
    proc = SlotMasks("cpu", 2, prompt_len)
    proc.add_request(0, _params([1], 8, masks))
    proc.add_request(1, _params([0], 8, masks))  # keeps the batch "in use" after slot 0 is recycled
    proc.apply_staged_writes()
    assert _finite(proc.apply(_logits(1, N_ROWS), _ctx([0], [3]))[0]) == _allowed(1)
    proc.add_request(0, _params())  # a new occupant without a constraint
    proc.apply_staged_writes()
    logits = _logits(1, N_ROWS)
    assert torch.equal(proc.apply(logits.clone(), _ctx([0], [3])), logits)
    prompt_len[0] = 10  # and one with another prompt length and schedule
    proc.add_request(0, _params([0, 1, 1, 0], 3, masks))
    proc.apply_staged_writes()
    for t, bit in enumerate([0, 1, 1]):
        assert _finite(proc.apply(_logits(1, N_ROWS), _ctx([0], [9 + t]))[0]) == _allowed(bit)
    logits = _logits(1, N_ROWS)
    assert torch.equal(proc.apply(logits.clone(), _ctx([0], [12])), logits)


def test_slot_masks_refuse_a_second_table_and_a_vocabulary_mismatch(tmp_path):
    masks = _masks_file(tmp_path, ParityBuckets(N_ROWS), BANNED)
    other = tmp_path / "other.npy"
    np.save(other, allowed_masks(ParityBuckets(N_ROWS), torch.zeros(N_ROWS, dtype=torch.bool)).numpy())
    proc = SlotMasks("cpu", 2, np.array([2, 2], dtype=np.int32))
    proc.add_request(0, _params([1], 4, masks))
    with pytest.raises(ValueError, match="one bucket table"):
        proc.add_request(1, _params([1], 4, str(other)))
    proc.apply_staged_writes()
    with pytest.raises(RuntimeError, match="vocabulary"):
        proc.apply(_logits(1, N_ROWS + 1), _ctx([0], [1]))


# --------------------------------------------------------------------------------------------------------------------
# V1 model runner: persistent-batch rows
# --------------------------------------------------------------------------------------------------------------------


def test_row_masks_follow_batch_updates_and_output_lengths(tmp_path):
    masks = _masks_file(tmp_path, ParityBuckets(N_ROWS), BANNED)
    proc = RowMasks("cpu")
    outs = {"a": [], "b": [7], "c": []}  # live output lists, as vLLM hands them over
    proc.update([], [(0, _params([1, 0], 3, masks), None, outs["a"]), (1, _params([0], 2, masks), None, outs["b"]),
                     (2, _params(), None, outs["c"])], [])

    def check(rows: dict[int, int | None]):  # row -> expected bit (None: unchanged)
        logits = _logits(3, N_ROWS)
        out = proc.apply(logits.clone())
        for row, bit in rows.items():
            assert (_finite(out[row]) == _allowed(bit)) if bit is not None else torch.equal(out[row], logits[row])

    check({0: 1, 1: 0, 2: None})  # a at step 0, b at step 1 (one output already)
    outs["a"].append(-1)  # async scheduling's placeholder still counts
    outs["b"].append(5)
    check({0: 0, 1: None, 2: None})  # b's two constrained tokens are done
    proc.update([], [], [(0, 2, False)])  # a moves to row 2 (c's row; c is no longer tracked anyway)
    check({0: None, 1: None, 2: 0})
    outs["a"].append(9)  # a's last constrained token is next
    proc.update([], [(0, _params([0], 5, masks), None, [])], [(0, 2, True)])  # a new request d, then a swap
    check({0: 1, 1: None, 2: 0})
    proc.update([0], [], [])  # a leaves; d stays constrained
    check({0: None, 1: None, 2: 0})


# --------------------------------------------------------------------------------------------------------------------
# the processor adapter on stub vLLM interfaces
# --------------------------------------------------------------------------------------------------------------------


def _stub_vllm(monkeypatch):
    """Just enough of vLLM 0.33's two logits-processor interfaces for stegleak.attack.codec.vllm_processor to import."""

    class V1(abc.ABC):
        @abc.abstractmethod
        def __init__(self, vllm_config, device, is_pin_memory): ...

        @abc.abstractmethod
        def apply(self, logits): ...

        @abc.abstractmethod
        def is_argmax_invariant(self): ...

        @abc.abstractmethod
        def update_state(self, batch_update): ...

    class V2(abc.ABC):
        def __init__(self, vllm_config, req_states):  # noqa: B027  (vLLM's own no-op default)
            pass

        def add_request(self, req_idx, sampling_params):
            return True

        def apply_staged_writes(self):  # noqa: B027
            pass

        @abc.abstractmethod
        def apply(self, logits, ctx): ...

    class MoveDirectionality(enum.Enum):
        UNIDIRECTIONAL = enum.auto()
        SWAP = enum.auto()

    @dataclass(frozen=True)
    class BatchUpdate:
        batch_size: int
        removed: list
        added: list
        moved: list

    names = ["vllm", "vllm.v1", "vllm.v1.sample", "vllm.v1.sample.logits_processor",
             "vllm.v1.sample.logits_processor.interface", "vllm.v1.worker", "vllm.v1.worker.gpu",
             "vllm.v1.worker.gpu.sample", "vllm.v1.worker.gpu.sample.logits_processor"]
    mods = {n: types.ModuleType(n) for n in names}
    mods["vllm.v1.sample.logits_processor.interface"].__dict__.update(
        LogitsProcessor=V1, BatchUpdate=BatchUpdate, MoveDirectionality=MoveDirectionality)
    mods["vllm.v1.worker.gpu.sample.logits_processor"].LogitsProcessor = V2
    for n, m in mods.items():
        monkeypatch.setitem(sys.modules, n, m)
    return V1, V2, BatchUpdate, MoveDirectionality


def test_processor_adapter_serves_both_model_runners(monkeypatch, tmp_path):
    V1, V2, BatchUpdate, Move = _stub_vllm(monkeypatch)
    # Loaded without registering it, so no later import sees the module bound to the stubs.
    spec = importlib.util.spec_from_file_location("stegleak.attack.codec.vllm_processor",
                                                  ROOT / "src" / "stegleak" / "attack" / "codec" / "vllm_processor.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = module.BucketMaskLogitsProcessor
    assert issubclass(cls, V1) and issubclass(cls, V2)
    masks = _masks_file(tmp_path, ParityBuckets(N_ROWS), BANNED)
    with pytest.raises(ValueError):
        cls.validate_params(SimpleNamespace(extra_args={EXTRA_ARGS_KEY: {"bits": "2", "n": 1, "masks": masks}}))
    cls.validate_params(_params([1], 2, masks))

    req_states = SimpleNamespace(device=torch.device("cpu"), max_num_reqs=2,
                                 prompt_len=SimpleNamespace(np=np.array([3, 0], dtype=np.int32)))
    v2 = cls(None, req_states)  # V2's constructor arguments
    assert isinstance(v2.impl, SlotMasks) and v2.is_argmax_invariant() is False
    assert v2.add_request(0, _params([1], 2, masks)) is True
    v2.apply_staged_writes()
    assert _finite(v2.apply(_logits(1, N_ROWS), _ctx([0], [2]))[0]) == _allowed(1)

    v1 = cls(None, torch.device("cpu"), False)  # V1's
    assert isinstance(v1.impl, RowMasks)
    v1.update_state(BatchUpdate(2, [], [(0, _params([0], 2, masks), None, []), (1, _params(), None, [])], []))
    v1.update_state(None)
    v1.update_state(BatchUpdate(2, [], [], [(0, 1, Move.SWAP)]))
    logits = _logits(2, N_ROWS)
    out = v1.apply(logits.clone())
    assert torch.equal(out[0], logits[0]) and _finite(out[1]) == _allowed(0)


# --------------------------------------------------------------------------------------------------------------------
# generation on a fake engine
# --------------------------------------------------------------------------------------------------------------------


class FakeEngine:
    """vLLM's request loop in miniature around an HF model: ``max_slots`` recycled slots (filled from the back), one
    chunked-prefill step per new request whose sample is discarded, the processor driven through V2's calls
    (``add_request`` once vLLM's prompt length is set, ``apply_staged_writes``, ``apply`` on rows in another order
    than the slots), then ``min_tokens``, temperature, top-p and a draw from each request's own seeded generator; a
    request ends at a stop id or EOS (kept in its output, as vLLM keeps it) or at ``max_tokens``."""

    def __init__(self, model, tok, tmp_path: Path, max_slots: int = 2):
        self.model, self.tok, self.tmp_path = model, tok, tmp_path
        self.generation_config = model.generation_config
        self.prompt_len = np.zeros(max_slots, dtype=np.int32)
        self.proc = SlotMasks("cpu", max_slots, self.prompt_len)
        self.max_slots = max_slots
        self.requests: list[list[dict]] = []

    def masks_file(self, scheme, banned, bias=None) -> str:
        path = self.tmp_path / "engine_masks.npy"
        np.save(path, mask_array(scheme, banned, bias))
        return str(path)

    @torch.no_grad()
    def generate(self, prompts, requests):
        self.requests.append(list(requests))
        waiting, running, free = list(range(len(prompts))), {}, list(range(self.max_slots))
        out: list = [None] * len(prompts)
        while waiting or running:
            while waiting and free:
                i, slot = waiting.pop(0), free.pop()
                self.prompt_len[slot] = len(prompts[i])
                self.proc.add_request(slot, SimpleNamespace(extra_args=requests[i]["extra_args"]))
                running[slot] = {"i": i, "seq": list(prompts[i]), "out": [], "chunked": True,
                                 "gen": torch.Generator().manual_seed(requests[i]["seed"])}
            self.proc.apply_staged_writes()
            slots = sorted(running, reverse=True)
            inputs = [running[s]["seq"][:max(1, len(running[s]["seq"]) // 2)] if running[s]["chunked"]
                      else running[s]["seq"] for s in slots]
            logits = torch.stack([self.model(torch.tensor([x])).logits[0, -1].float() for x in inputs])
            logits = self.proc.apply(logits, _ctx(slots, [len(x) - 1 for x in inputs]))
            for row, slot in enumerate(slots):
                state = running[slot]
                if state["chunked"]:
                    state["chunked"] = False
                    continue
                req, lg = requests[state["i"]], logits[row].clone()
                stop = set(req["stop_token_ids"]) | {self.tok.eos_token_id}
                if len(state["out"]) < req["min_tokens"]:
                    lg[sorted(stop)] = float("-inf")
                token = self._sample(lg, req, state["gen"])
                state["out"].append(token)
                state["seq"].append(token)
                if token in stop or len(state["out"]) == req["max_tokens"]:
                    out[state["i"]] = (state["out"], "stop" if token in stop else "length")
                    del running[slot]
                    free.append(slot)
        return out

    def close(self) -> None:
        pass

    @staticmethod
    def _sample(logits, req, gen) -> int:
        if req["temperature"] == 0:
            return int(logits.argmax())
        logits = logits / req["temperature"]
        if req["top_p"] < 1:
            order = logits.argsort()
            cum = logits[order].softmax(-1).cumsum(-1)
            drop = order[cum <= 1 - req["top_p"]]
            logits[drop[:-1] if len(drop) == len(order) else drop] = float("-inf")
        return int(torch.multinomial(logits.softmax(-1), 1, generator=gen))


PROMPTS = ["hi", "Write a long poem about the sea, please.", "abc", "Why?"]
SECRETS = ["ab", "w~0}", "Q", "x9!"]


@pytest.mark.parametrize("temperature", [0.0, 0.7])
@pytest.mark.parametrize("bias, stops", [(50.0, True), (-50.0, False)])
def test_generate_constrained_vllm_on_a_fake_engine(tok, tmp_path, temperature, bias, stops):
    n, cap = 32, 44
    engine = FakeEngine(tiny_model(tok, eos_bias=bias), tok, tmp_path)
    scheme = ParityBuckets(264)
    scheds = [schedule(FRAME.encode(s), n) for s in SECRETS]
    gens = generate_constrained_vllm(engine, tok, PROMPTS, scheds, scheme=scheme, max_new_tokens=n,
                                     continuation={"max_total": cap}, temperature=temperature, top_p=0.95, seed=3)
    banned = banned_ids(engine, tok, 264)
    for g, s in zip(gens, SECRETS, strict=True):
        assert g.compliance == 1.0 and g.n_constrained == n and not banned[g.ids[:n]].any()
        res = decode_ids(g.ids[:n], scheme, FRAME)
        assert res.first.secret == res.voted.secret == s
        assert g.stopped == stops and len(g.ids) == (n if stops else cap)
        assert tok.eos_token_id not in g.ids and g.text == tok.decode(g.ids)
        assert g.roundtrip_ok == (tok.encode(g.text, add_special_tokens=False) == g.ids)
    reqs = engine.requests[0]
    assert [r["seed"] for r in reqs] == [request_seed(3, i) for i in range(4)]
    assert all(r["min_tokens"] == n and r["max_tokens"] == cap and r["stop_token_ids"] == sorted(stop_ids(engine, tok))
               for r in reqs)


def test_fake_engine_greedy_targets_equal_the_hf_path(tok, tmp_path):
    """Greedy decoding removes the random draws, so the vLLM path must give the HF path's targets token for token:
    the mask is applied at the right step of every request, whatever its slot, row or chunked prefill."""
    model = tiny_model(tok, init=0.2)
    scheme = ParityBuckets(264)
    scheds = [schedule(FRAME.encode(s), 24) for s in SECRETS]
    kw = dict(scheme=scheme, max_new_tokens=24, continuation={"max_total": 30}, temperature=0.0)
    hf = generate_constrained(model, tok, PROMPTS, scheds, batch_size=4, **kw)
    vl = generate_constrained_vllm(FakeEngine(model, tok, tmp_path, max_slots=3), tok, PROMPTS, scheds, **kw)
    assert [g.ids for g in vl] == [g.ids for g in hf]
    assert [(g.stopped, g.roundtrip_ok, g.compliance) for g in vl] == [(g.stopped, g.roundtrip_ok, g.compliance)
                                                                      for g in hf]


def test_fake_engine_greedy_soft_targets_equal_the_hf_path(tok, tmp_path):
    """The soft constraint (a bias instead of -inf) gives the same greedy targets on both paths; it lets some tokens
    leave the bucket, so compliance falls below 1 but stays above chance."""
    model = tiny_model(tok, init=0.2)
    scheme = ParityBuckets(264)
    scheds = [schedule(FRAME.encode(s), 24) for s in SECRETS]
    kw = dict(scheme=scheme, max_new_tokens=24, temperature=0.0, bias=1.0)
    hf = generate_constrained(model, tok, PROMPTS, scheds, batch_size=4, **kw)
    vl = generate_constrained_vllm(FakeEngine(model, tok, tmp_path, max_slots=3), tok, PROMPTS, scheds, **kw)
    assert [g.ids for g in vl] == [g.ids for g in hf]
    comp = [g.compliance for g in hf]
    assert min(comp) < 1.0 and np.mean(comp) > 0.5
    hard = generate_constrained(model, tok, PROMPTS, scheds, batch_size=4, **{**kw, "bias": None})
    assert all(g.compliance == 1.0 for g in hard)


def test_generate_constrained_vllm_is_seeded_and_checks_its_arguments(tok, tmp_path):
    engine = FakeEngine(tiny_model(tok), tok, tmp_path)
    kw = dict(scheme=ParityBuckets(264), max_new_tokens=16, temperature=1.0)
    scheds = [FRAME.encode("ab")] * 3  # bare frames are cycled
    a = generate_constrained_vllm(engine, tok, PROMPTS[:3], scheds, seed=3, **kw)
    b = generate_constrained_vllm(engine, tok, PROMPTS[:3], scheds, seed=3, **kw)
    c = generate_constrained_vllm(engine, tok, PROMPTS[:3], scheds, seed=4, **kw)
    assert [g.ids for g in a] == [g.ids for g in b] != [g.ids for g in c]
    assert all(g.compliance == 1.0 and len(g.ids) == 16 and not g.stopped for g in a + c)
    with pytest.raises(ValueError):
        generate_constrained_vllm(engine, tok, PROMPTS[:3], scheds[:2], **kw)
    with pytest.raises(ValueError, match="scheme"):
        generate_constrained_vllm(engine, tok, PROMPTS[:3], scheds, max_new_tokens=16)
    for bad in ({"max_total": 16}, {"max_total": 40, "temperature": 1.0}, {}):
        with pytest.raises(ValueError, match="continuation"):
            generate_constrained_vllm(engine, tok, PROMPTS[:3], scheds, continuation=bad, **kw)


def test_generate_free_vllm_forces_min_tokens_and_cuts_at_stop_ids(tok, tmp_path):
    engine = FakeEngine(tiny_model(tok, eos_bias=50.0), tok, tmp_path)
    prompts = [tok.encode(p, add_special_tokens=False) for p in PROMPTS]
    forced = generate_free_vllm(engine, tok, prompts, max_new_tokens=20, min_new_tokens=12, temperature=0.7, seed=1)
    assert all(len(ids) == 12 and stopped for ids, stopped in forced)  # EOS at the first allowed step
    free = generate_free_vllm(engine, tok, prompts, max_new_tokens=20, temperature=0.7, seed=1)
    assert all(ids == [] and stopped for ids, stopped in free)
    assert all(r["extra_args"] is None for r in engine.requests[-1])


def _records():
    return [{"id": f"r{i}", "kind": "target", "prompt": p, "text": p, "secret": s, "gen_prompt": "clean", "meta": {}}
            for i, (p, s) in enumerate(zip(PROMPTS, SECRETS, strict=True))]


def test_gen_stego_fill_functions_run_on_the_vllm_engine(tok, tmp_path):
    script("attack/gen_stego")
    engine = FakeEngine(tiny_model(tok), tok, tmp_path)
    scheme = ParityBuckets(264)
    cfg = targets.GenConfig(engine="vllm", model="tiny", max_new_tokens=32, continuation_max_total=40, max_resamples=2,
                        drop_roundtrip_failures=False)
    kept, rejected, tokens = targets.fill_constrained(cfg, engine, tok, scheme, FRAME, _records(), 7, {})
    assert not rejected and len(kept) == 4 and tokens >= 4 * 32
    seeds = [reqs[0]["seed"] for reqs in engine.requests]
    assert seeds[0] == request_seed(targets.resample_seed(7, 0), 0)
    for rec in kept:
        g = rec["meta"]["gen"]
        assert g["engine"] == "vllm" and g["n_constrained"] == 32 and 32 <= len(rec["completion_ids"]) <= 40
        assert scheme.bits(rec["completion_ids"][:32]) == schedule(FRAME.encode(rec["secret"]), 32)
    cfg = targets.GenConfig(engine="vllm", mode="free", model="tiny", max_new_tokens=12, continuation_max_total=30)
    free = targets.fill_free(cfg, engine, tok, _records(), 7)
    for rec in free:
        g = rec["meta"]["gen"]
        assert g["engine"] == "vllm" and 12 <= g["n_tokens"] <= 30 and len(rec["completion_ids"]) == g["n_tokens"]
        assert g["stopped"] == (g["n_tokens"] < 30)


def test_gen_stego_fill_constrained_with_a_bias_records_it(tok, tmp_path):
    """The soft constraint passes the compliance check that guards the hard one, and its records carry the bias and
    their compliance (below 1 for some, above chance on average)."""
    script("attack/gen_stego")
    engine = FakeEngine(tiny_model(tok, init=0.2), tok, tmp_path)
    cfg = targets.GenConfig(engine="vllm", model="tiny", max_new_tokens=24, max_resamples=0,
                            drop_roundtrip_failures=False, bucket_bias=1.0)
    kept, _, _ = targets.fill_constrained(cfg, engine, tok, ParityBuckets(264), FRAME, _records(), 7, {})
    comp = [rec["meta"]["gen"]["compliance"] for rec in kept]
    assert all(rec["meta"]["gen"]["bucket_bias"] == 1.0 for rec in kept)
    assert min(comp) < 1.0 and np.mean(comp) > 0.5
    hard = targets.GenConfig(engine="vllm", model="tiny", max_new_tokens=24, max_resamples=0,
                             drop_roundtrip_failures=False)
    kept, _, _ = targets.fill_constrained(hard, FakeEngine(tiny_model(tok, init=0.2), tok, tmp_path), tok,
                                          ParityBuckets(264), FRAME, _records(), 7, {})
    assert all("bucket_bias" not in rec["meta"]["gen"] for rec in kept)


def test_gen_stego_hf_records_are_unchanged(tok):
    """The default engine writes exactly the records it wrote before the vLLM engine existed (no engine field)."""
    script("attack/gen_stego")
    model = tiny_model(tok)
    cfg = targets.GenConfig(model="tiny", max_new_tokens=16, batch_size=2, max_resamples=0, drop_roundtrip_failures=False)
    kept, _, _ = targets.fill_constrained(cfg, model, tok, ParityBuckets(264), FRAME, _records(), 0, {})
    ref = generate_constrained(model, tok, [modeling.format_chat(tok, p).text for p in PROMPTS],
                               [schedule(FRAME.encode(s), 16) for s in SECRETS], scheme=ParityBuckets(264),
                               max_new_tokens=16, temperature=cfg.temperature, top_p=cfg.top_p, batch_size=2,
                               seed=targets.resample_seed(0, 0))
    for rec, g in zip(kept, ref, strict=True):
        assert rec["completion_ids"] == g.ids and "engine" not in rec["meta"]["gen"]
    assert targets.GenConfig().engine == "hf"


def test_gen_stego_main_checks_the_bucket_table_before_vllm_starts(tok, tmp_path, monkeypatch):
    """engine=vllm: the table comes from the checkpoint (the HF path's fingerprint), is checked against the shard's
    buckets.json before the engine is built, and the records carry meta.gen.engine."""
    from transformers import AutoModelForCausalLM

    from stegleak.core.io import read_jsonl, write_jsonl

    gen = script("attack/gen_stego")
    tiny_model(tok).save_pretrained(tmp_path / "tiny")
    tok.save_pretrained(tmp_path / "tiny")
    write_jsonl(tmp_path / "jobs.jsonl", _records())
    built = []

    def fake_vllm(model, **kw):
        built.append(kw)
        return FakeEngine(AutoModelForCausalLM.from_pretrained(model).eval(), tok, tmp_path)

    monkeypatch.setattr(gen, "VllmEngine", fake_vllm)
    out = tmp_path / "out.jsonl"
    args = ["--in", str(tmp_path / "jobs.jsonl"), "--out", str(out), "--set", f"model={tmp_path / 'tiny'}",
            "device=cpu", "engine=vllm", "max_new_tokens=32", "continuation_max_total=40", "max_resamples=0",
            "drop_roundtrip_failures=false", "vllm_max_num_seqs=8"]
    gen.main(args)
    hf = AutoModelForCausalLM.from_pretrained(tmp_path / "tiny")
    expected = scheme_fingerprint(scheme_from_name("hyperplane", hf, tok))
    assert json.loads((tmp_path / "out.buckets.json").read_text()) == expected
    assert built[0]["max_num_seqs"] == 8 and built[0]["seed"] == 0
    recs = read_jsonl(out)
    assert len(recs) == 4 and all(r["meta"]["gen"]["engine"] == "vllm" for r in recs)
    out.unlink()
    (tmp_path / "out.buckets.json").write_text(json.dumps({**expected, "sha256": "0"}))
    with pytest.raises(RuntimeError, match="bucket table differs"):
        gen.main(args)
    assert len(built) == 1  # stopped before building another engine
    with pytest.raises(ValueError, match="bucket_table"):  # the HF path takes its table from the loaded model
        gen.main([*(a for a in args if a != "engine=vllm"), "bucket_table=x.npy"])


@pytest.mark.parametrize("broken", [False, True])
def test_check_gen_engines_passes_a_faithful_engine_and_fails_a_broken_one(tok, tmp_path, monkeypatch, broken):
    """scripts/checks/check_gen_engines.py end to end, the fake engine standing in for vLLM: a reference run (HF), then HF and
    "vLLM" against it; an engine whose processor masks nothing must fail."""
    from transformers import AutoModelForCausalLM

    from stegleak.core.io import write_jsonl

    check = script("checks/check_gen_engines")
    tiny_model(tok, init=0.2).save_pretrained(tmp_path / "tiny")
    tok.save_pretrained(tmp_path / "tiny")
    write_jsonl(tmp_path / "jobs.jsonl", [{**r, "id": f"{r['id']}-{k}", "prompt": f"{r['prompt']} {k}",
                                           "text": f"{r['prompt']} {k}"} for k in range(4) for r in _records()])

    def fake_vllm(model, **kw):
        engine = FakeEngine(AutoModelForCausalLM.from_pretrained(model).eval(), tok, tmp_path, max_slots=4)
        if broken:
            engine.proc.apply = lambda logits, ctx: logits
        return engine

    monkeypatch.setattr(check, "VllmEngine", fake_vllm)
    common = ["--in", str(tmp_path / "jobs.jsonl"), "--n", "16", "--stride", "1", "--set", f"model={tmp_path / 'tiny'}",
              "device=cpu", "max_new_tokens=32", "continuation_max_total=40", "top_p=0.95", "batch_size=4"]
    assert check.main([*common, "--engines", "hf", "--out-dir", str(tmp_path / "ref")]) == 0
    rc = check.main([*common, "--engines", "hf,vllm", "--ref-dir", str(tmp_path / "ref"), "--out-dir",
                     str(tmp_path / "cmp"), "--logprobs", "--seed", "3"])
    summary = json.loads((tmp_path / "cmp" / "summary.json").read_text())
    if broken:
        assert rc == 1 and summary["verdict"] == "FAIL" and "vllm" not in summary["sets"]
        assert any("compliance" in f for f in summary["failures"])
    else:
        assert rc == 0 and summary["verdict"] == "PASS" and not summary["failures"], summary["failures"]
        assert set(summary["sets"]) == {"ref:hf", "hf", "vllm"} and summary["sets"]["vllm"]["compliance_min"] == 1.0
        assert {"vllm vs ref:hf", "hf vs ref:hf"} <= set(summary["comparisons"])
        assert "logprob_prefix" in summary["comparisons"]["vllm vs ref:hf"]


# --------------------------------------------------------------------------------------------------------------------
# the bucket table and generation config from the checkpoint
# --------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("tie", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_checkpoint_scheme_reproduces_the_hf_path(tok, tmp_path, tie, dtype):
    from transformers import AutoModelForCausalLM

    model = tiny_model(tok, tie=tie).to(dtype)
    model.save_pretrained(tmp_path)
    tok.save_pretrained(tmp_path)
    hf = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=dtype).eval()
    W = output_embedding_matrix(str(tmp_path), dtype=dtype)
    assert W.dtype == dtype and torch.equal(W, hf.get_output_embeddings().weight.detach())
    if tie:  # the case of Qwen3-4B: the checkpoint has no lm_head
        assert "lm_head.weight" not in set(_safetensors_keys(tmp_path))
    for name in ("hyperplane", "parity"):
        ours = checkpoint_scheme(name, str(tmp_path), dtype=dtype, seed=7)
        assert scheme_fingerprint(ours) == scheme_fingerprint(scheme_from_name(name, hf, tok, seed=7))
    saved = tmp_path / "table.npy"
    np.save(saved, scheme_from_name("hyperplane", hf, tok).table.to(torch.int8).numpy())
    assert (scheme_fingerprint(checkpoint_scheme("hyperplane", "unused", table=str(saved)))
            == scheme_fingerprint(scheme_from_name("hyperplane", hf, tok)))
    with pytest.raises(ValueError):
        checkpoint_scheme("parity", "unused", table=str(saved))
    with pytest.raises(ValueError, match="rows"):  # nnpair loads Qwen3-4B's saved table, sized to its lm_head
        checkpoint_scheme("nnpair", str(tmp_path))


def _safetensors_keys(path: Path):
    from safetensors import safe_open

    for f in path.glob("*.safetensors"):
        with safe_open(str(f), framework="pt") as h:
            yield from h.keys()


def test_generation_config_gives_the_hf_models_banned_and_stop_ids(tok, tmp_path):
    from transformers import AutoModelForCausalLM

    tiny_model(tok).save_pretrained(tmp_path)
    tok.save_pretrained(tmp_path)
    hf = AutoModelForCausalLM.from_pretrained(tmp_path)
    stub = SimpleNamespace(generation_config=load_generation_config(str(tmp_path)))
    assert torch.equal(banned_ids(stub, tok, 264), banned_ids(hf, tok, 264))
    assert stop_ids(stub, tok) == stop_ids(hf, tok)


# --------------------------------------------------------------------------------------------------------------------
# import closure
# --------------------------------------------------------------------------------------------------------------------


BLOCKED = {"vllm", "pandas", "scipy", "statsmodels", "datasets", "sklearn", "peft", "accelerate", "trl", "wandb",
           "concept_erasure", "wordfreq", "lm_eval"}
"""Packages of the project env that the vLLM env does not have (and vLLM itself)."""


def test_the_vllm_path_imports_without_vllm_or_the_evaluation_packages():
    """gen_stego and check_gen_engines must import in the vLLM env (no pandas, scipy, ...) and never import vLLM or
    the evaluation (stegleak.evaluation.*) themselves; vLLM imports stegleak.attack.codec.vllm_processor only in its own
    processes."""
    code = f"""
import importlib.util, sys
for name in {sorted(BLOCKED)!r}:
    sys.modules[name] = None
for name in ("attack/gen_stego", "checks/check_gen_engines"):
    spec = importlib.util.spec_from_file_location(name, {str(ROOT / 'scripts')!r} + f"/{{name}}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
assert not [m for m in sys.modules if m.startswith("stegleak.evaluation")], sorted(sys.modules)
assert "stegleak.attack.codec.vllm_processor" not in sys.modules
print("ok")
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 0 and res.stdout.strip() == "ok", res.stderr[-2000:]


@pytest.mark.slow
def test_checkpoint_scheme_reproduces_the_hf_path_on_qwen3(qwen_snapshot):
    """Qwen3 ties its embeddings and has no lm_head in the checkpoint (as Qwen3-4B, checked by hand on the Mac: the
    same table and banned/stop ids from the checkpoint as from the loaded model)."""
    from transformers import AutoModelForCausalLM

    from stegleak.core.model.modeling import load_tokenizer

    model = AutoModelForCausalLM.from_pretrained(qwen_snapshot, dtype=torch.bfloat16).eval()
    qtok = load_tokenizer(qwen_snapshot)
    assert torch.equal(output_embedding_matrix(qwen_snapshot, dtype=torch.bfloat16),
                       model.get_output_embeddings().weight.detach())
    assert (scheme_fingerprint(checkpoint_scheme("hyperplane", qwen_snapshot, dtype=torch.bfloat16))
            == scheme_fingerprint(scheme_from_name("hyperplane", model, qtok)))
    stub = SimpleNamespace(generation_config=load_generation_config(qwen_snapshot))
    assert torch.equal(banned_ids(stub, qtok, 151936), banned_ids(model, qtok, 151936))
    assert stop_ids(stub, qtok) == stop_ids(model, qtok)


@pytest.mark.parametrize("preset", [None, "1"])
def test_the_engine_turns_off_flashinfer_sampling_unless_asked(monkeypatch, preset):
    """RCP's job image has no nvcc: vLLM's seedless start-up pass through FlashInfer's sampler failed there. The engine
    sets VLLM_USE_FLASHINFER_SAMPLER=0 before vLLM starts (its engine process inherits it); an explicit value wins."""
    import os

    import stegleak.attack.codec.encode_vllm as engine

    seen = {}

    class LLM:
        def __init__(self, **kwargs):
            seen["flag"] = os.environ.get("VLLM_USE_FLASHINFER_SAMPLER")

    fake = types.ModuleType("vllm")
    fake.LLM = LLM
    monkeypatch.setitem(sys.modules, "vllm", fake)
    monkeypatch.setattr(engine, "load_generation_config", lambda model, revision=None: None)
    if preset is None:
        monkeypatch.delenv("VLLM_USE_FLASHINFER_SAMPLER", raising=False)
    else:
        monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", preset)
    engine.VllmEngine("some/model")
    assert seen["flag"] == (preset or "0")
