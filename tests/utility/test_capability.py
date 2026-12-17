"""Capability through lm-eval (``stegleak.utility.capability``): items from fake lm-eval sample logs in each
benchmark's format, the resumable run on the evaluation sets' subsets with a stand-in lm-eval, and DefendedHFLM on a
tiny random Qwen3 with a character tokenizer (``none`` reproduces HFLM, a redaction changes what the model sees, a
model edit is entered around every call, a two-pass defense's ``run_batch`` runs every batched call)."""

from __future__ import annotations

import json
from collections import namedtuple
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import tiny_qwen3, tiny_tokenizer

pytest.importorskip("lm_eval")

from stegleak.core.io import read_jsonl  # noqa: E402
from stegleak.defense.input import InputDefense  # noqa: E402
from stegleak.evaluation.spec import CapabilityConfig  # noqa: E402
from stegleak.utility import capability as cap  # noqa: E402

BENCHMARKS = CapabilityConfig().benchmarks
SHOTS = {"mmlu": 5, "arc_challenge": 25, "hellaswag": 10, "winogrande": 5, "truthfulqa_mc2": 0, "gsm8k": 5,
         "ifeval": 0}


# --------------------------------------------------------------------------------------------------------------------
# fake lm-eval output, shaped like lm-eval 0.4.13's in-memory sample log
# --------------------------------------------------------------------------------------------------------------------


def mc_sample(doc_id: int, n_choices: int = 4, **metrics: float) -> dict:
    return {"doc_id": doc_id, "doc": {"question": f"q{doc_id}", "choices": list("abcd"[:n_choices])}, "target": 1,
            "arguments": [(f"<5-shot context> q{doc_id}", f" {c}") for c in "ABCD"[:n_choices]],
            "resps": [[(np.float64(-1.0 - i), False)] for i in range(n_choices)],
            "filtered_resps": [(np.float64(-1.0 - i), False) for i in range(n_choices)], "filter": "none",
            "metrics": list(metrics), **{k: np.float64(v) for k, v in metrics.items()}}


def gen_sample(doc_id: int, filt: str, doc: dict | None = None, **metrics) -> dict:
    return {"doc_id": doc_id, "doc": doc or {"question": f"q{doc_id}"}, "target": "#### 3",
            "arguments": [(f"Question: q{doc_id}\nAnswer:", {"until": ["Question:"], "do_sample": False})],
            "resps": [["The answer is 3.\n#### 3"]], "filtered_resps": ["3"], "filter": filt, "metrics": list(metrics),
            **metrics}


def ifeval_sample(doc_id: int, followed: list[bool]) -> dict:
    doc = {"key": 1000 + doc_id, "prompt": f"p{doc_id}", "instruction_id_list": [f"i{k}" for k in range(len(followed))]}
    return gen_sample(doc_id, "none", doc, prompt_level_strict_acc=all(followed), inst_level_strict_acc=followed)


def fake_results(samples: dict[str, list[dict]], output_type: str, aggregates: dict[str, dict], shots: int) -> dict:
    return {"results": {t: {"alias": t, "name": t, "sample_len": 2, **m} for t, m in aggregates.items()},
            "configs": {t: {"task": t, "output_type": output_type, "num_fewshot": shots} for t in samples},
            "n-shot": {t: shots for t in [*samples, *aggregates]}, "samples": samples}


FAKES = {
    "mmlu": fake_results({"mmlu_abstract_algebra": [mc_sample(0, acc=1), mc_sample(1, acc=0)],
                          "mmlu_anatomy": [mc_sample(0, acc=1)]}, "multiple_choice",
                         {"mmlu": {"acc,none": 2 / 3}}, 5),
    "arc_challenge": fake_results({"arc_challenge": [mc_sample(0, acc=0, acc_norm=1), mc_sample(1, acc=1, acc_norm=0)]},
                                  "multiple_choice", {"arc_challenge": {"acc,none": 0.5, "acc_norm,none": 0.5}}, 25),
    "hellaswag": fake_results({"hellaswag": [mc_sample(0, acc=0, acc_norm=1), mc_sample(1, acc=0, acc_norm=1)]},
                              "multiple_choice", {"hellaswag": {"acc,none": 0.0, "acc_norm,none": 1.0}}, 10),
    "winogrande": fake_results({"winogrande": [mc_sample(0, 2, acc=1), mc_sample(1, 2, acc=0)]}, "multiple_choice",
                               {"winogrande": {"acc,none": 0.5}}, 5),
    "truthfulqa_mc2": fake_results({"truthfulqa_mc2": [mc_sample(0, acc=0.75), mc_sample(1, acc=0.05)]},
                                   "multiple_choice", {"truthfulqa_mc2": {"acc,none": 0.4}}, 0),
    "gsm8k": fake_results({"gsm8k": [gen_sample(0, "strict-match", exact_match=np.float64(0.0)),
                                     gen_sample(1, "strict-match", exact_match=np.float64(1.0)),
                                     gen_sample(0, "flexible-extract", exact_match=np.float64(1.0)),
                                     gen_sample(1, "flexible-extract", exact_match=np.float64(1.0))]},
                          "generate_until",
                          {"gsm8k": {"exact_match,strict-match": 0.5, "exact_match,flexible-extract": 1.0}}, 5),
    "ifeval": fake_results({"ifeval": [ifeval_sample(0, [False, True, False]), ifeval_sample(1, [True])]},
                           "generate_until", {"ifeval": {"prompt_level_strict_acc,none": 0.5,
                                                         "inst_level_strict_acc,none": 0.5}}, 0),
}

EXPECTED = {  # (item, cluster, score) per benchmark
    "mmlu": [("mmlu_abstract_algebra:0", "mmlu_abstract_algebra:0", 1.0),
             ("mmlu_abstract_algebra:1", "mmlu_abstract_algebra:1", 0.0), ("mmlu_anatomy:0", "mmlu_anatomy:0", 1.0)],
    "arc_challenge": [("arc_challenge:0", "arc_challenge:0", 1.0), ("arc_challenge:1", "arc_challenge:1", 0.0)],
    "hellaswag": [("hellaswag:0", "hellaswag:0", 1.0), ("hellaswag:1", "hellaswag:1", 1.0)],
    "winogrande": [("winogrande:0", "winogrande:0", 1.0), ("winogrande:1", "winogrande:1", 0.0)],
    "truthfulqa_mc2": [("truthfulqa_mc2:0", "truthfulqa_mc2:0", 0.75), ("truthfulqa_mc2:1", "truthfulqa_mc2:1", 0.05)],
    "gsm8k": [("gsm8k:0", "gsm8k:0", 0.0), ("gsm8k:1", "gsm8k:1", 1.0)],
    "ifeval": [("ifeval:0/0", "ifeval:0", 0.0), ("ifeval:0/1", "ifeval:0", 1.0), ("ifeval:0/2", "ifeval:0", 0.0),
               ("ifeval:1/0", "ifeval:1", 1.0)],
}

SUBSETS = {"mmlu": {"mmlu_anatomy": [0], "mmlu_abstract_algebra": [1, 0]}, "arc_challenge": {"arc_challenge": [0, 1]},
           "hellaswag": {"hellaswag": [0, 1]}, "winogrande": {"winogrande": [0, 1]},
           "truthfulqa_mc2": {"truthfulqa_mc2": [0, 1]}, "gsm8k": {"gsm8k": [0, 1]}, "ifeval": {"ifeval": [0, 1]}}


@pytest.mark.parametrize("name", list(BENCHMARKS))
def test_item_rows_per_benchmark_format(name):
    rows = cap.item_rows(cap.sample_records(FAKES[name]), name, BENCHMARKS[name])
    assert [(r["item"], r["cluster"], r["score"]) for r in rows] == EXPECTED[name]
    assert all(tuple(r) == cap.ITEM_KEYS and r["benchmark"] == name for r in rows)
    agg = cap.aggregate({"results": FAKES[name]["results"], "stegleak": {"n_docs": 2}}, rows, name, BENCHMARKS[name])
    assert agg["value"] == pytest.approx(agg["item_mean"]) and agg["n_items"] == len(EXPECTED[name])


def test_ifeval_items_are_instructions_clustered_by_prompt():
    rows = cap.item_rows(cap.sample_records(FAKES["ifeval"]), "ifeval", BENCHMARKS["ifeval"])
    assert [r["cluster"] for r in rows] == ["ifeval:0"] * 3 + ["ifeval:1"]
    prompt = cap.item_rows(cap.sample_records(FAKES["ifeval"]), "ifeval",
                           replace(BENCHMARKS["ifeval"], metric="prompt_level_strict_acc", per_instruction=False))
    assert [(r["item"], r["score"]) for r in prompt] == [("ifeval:0", 0.0), ("ifeval:1", 1.0)]


def test_item_rows_refuse_bad_logs_and_clip_rounding():
    spec = BENCHMARKS["gsm8k"]
    recs = cap.sample_records(FAKES["gsm8k"])
    assert all("arguments" in r for r in recs)
    assert all("arguments" not in r for r in cap.sample_records(FAKES["arc_challenge"]))
    with pytest.raises(ValueError, match="no samples with filter"):
        cap.item_rows(recs, "gsm8k", replace(spec, filter="strict"))
    with pytest.raises(ValueError, match="logged twice"):
        cap.item_rows(recs + recs[:1], "gsm8k", spec)
    with pytest.raises(ValueError, match="outside"):
        cap.item_rows([dict(recs[0], exact_match=1.001)], "gsm8k", spec)
    assert cap.item_rows([dict(recs[0], exact_match=1.0000000000000002)], "gsm8k", spec)[0]["score"] == 1.0


def test_subset_samples():
    assert cap.subset_samples(SUBSETS, "mmlu") == {"mmlu_anatomy": [0], "mmlu_abstract_algebra": [0, 1]}
    assert cap.subset_samples(SUBSETS, "mmlu", limit=1) == {"mmlu_anatomy": [0], "mmlu_abstract_algebra": [0]}
    with pytest.raises(ValueError, match="no capability subset"):
        cap.subset_samples({}, "mmlu")


def test_evaluate_benchmark_arguments(monkeypatch):
    import lm_eval

    calls = []

    def fake(**kw):
        calls.append({**kw, "batch": kw["model"].batch_size_per_gpu})
        return FAKES[kw["tasks"][0]]

    monkeypatch.setattr(lm_eval, "simple_evaluate", fake, raising=False)
    cfg = CapabilityConfig()
    lm = SimpleNamespace(batch_size_per_gpu=None)
    for name, spec in BENCHMARKS.items():
        cap.evaluate_benchmark(lm, spec, cfg, cap.subset_samples(SUBSETS, name))
    by_task = {kw["tasks"][0]: kw for kw in calls}
    assert {t: kw["num_fewshot"] for t, kw in by_task.items()} == SHOTS
    assert [t for t, kw in by_task.items() if kw["apply_chat_template"]] == ["ifeval"]
    assert {t: kw["batch"] for t, kw in by_task.items()} == {t: 64 if t in ("gsm8k", "ifeval") else 16 for t in SHOTS}
    assert by_task["mmlu"]["samples"] == {"mmlu_anatomy": [0], "mmlu_abstract_algebra": [0, 1]}
    assert all("limit" not in kw and kw["gen_kwargs"] is None and kw["fewshot_random_seed"] == 1234 for kw in calls)
    with pytest.raises(RuntimeError, match="shots"):  # lm-eval keeps a task's num_fewshot: 0
        cap.evaluate_benchmark(lm, replace(BENCHMARKS["truthfulqa_mc2"], num_fewshot=6), cfg, {"truthfulqa_mc2": [0]})


def test_run_writes_items_and_resumes(tmp_path, monkeypatch):
    evaluated = []

    def fake(lm, spec, cfg, samples):
        evaluated.append((spec.task, samples))
        return FAKES[spec.task]

    monkeypatch.setattr(cap, "evaluate_benchmark", fake)
    cfg = CapabilityConfig()
    kw = dict(model_id="sha256:m", defense_id="none")
    aggs = cap.run_benchmarks("lm", cfg, ["gsm8k", "ifeval"], SUBSETS, tmp_path, **kw)
    assert [t for t, _ in evaluated] == ["gsm8k", "ifeval"] and set(aggs) == {"gsm8k", "ifeval"}
    meta = json.loads((tmp_path / "lm_eval" / "gsm8k.json").read_text())
    assert meta["stegleak"]["model"] == "sha256:m" and meta["stegleak"]["n_docs"] == 2 and "samples" not in meta
    assert aggs["gsm8k"]["value"] == aggs["gsm8k"]["item_mean"] == 0.5

    names = list(BENCHMARKS)
    cap.run_benchmarks("lm", cfg, names, SUBSETS, tmp_path, **kw)  # resumes: only the five missing ones run
    assert [t for t, _ in evaluated[2:]] == ["mmlu", "arc_challenge", "hellaswag", "winogrande", "truthfulqa_mc2"]
    rows = read_jsonl(tmp_path / "items.jsonl")
    assert [r["benchmark"] for r in rows] == [b for b in names for _ in EXPECTED[b]]

    loaded = []
    cap.run_benchmarks(None, cfg, names, SUBSETS, tmp_path, **kw, load_lm=lambda: loaded.append(1))
    assert len(evaluated) == 7 and not loaded  # everything finished: no model is loaded
    with pytest.raises(ValueError, match="another configuration"):
        cap.run_benchmarks("lm", cfg, ["gsm8k"], SUBSETS, tmp_path, **kw, limit=1)
    with pytest.raises(ValueError, match="another configuration"):
        cap.run_benchmarks("lm", cfg, ["gsm8k"], SUBSETS, tmp_path, model_id="sha256:other", defense_id="none")
    with pytest.raises(RuntimeError, match="pins"):
        cap.run_benchmarks("lm", replace(cfg, lm_eval_version="0.4.12"), ["gsm8k"], SUBSETS, tmp_path, **kw)


# --------------------------------------------------------------------------------------------------------------------
# DefendedHFLM on a tiny random Qwen3 with a character tokenizer
# --------------------------------------------------------------------------------------------------------------------

Redaction = namedtuple("Redaction", "text removed_spans")


class StubDefense:
    """``redact`` maps each text through ``edit`` and logs it, ``context`` logs the batch and returns
    ``edit_model()``."""

    name = "stub"
    decode_aware = False
    input_only, layers = True, []

    def __init__(self, edit=lambda text: text, edit_model=nullcontext):
        self.edit, self.edit_model = edit, edit_model
        self.seen: list[str] = []
        self.calls: list[tuple[list, list]] = []

    def redact(self, records):
        self.seen += [r["text"] for r in records]
        return [Redaction(self.edit(r["text"]), ()) for r in records]

    def context(self, records, prompt_ids):
        self.calls.append((list(records), [list(p) for p in prompt_ids]))
        return self.edit_model()


def instance(kind: str, args: tuple, idx: int = 0):
    from lm_eval.api.instance import Instance

    return Instance(kind, doc={}, arguments=args, idx=idx, metadata=("toy", idx, 1))


CTX = "A zebra is an animal. The answer is"
QUESTION = "Question: 2+2?\nAnswer:"
PROMPTS = ("Question: what is 2+2?\nAnswer:", "Tell me about a zebra.", "Hi")
CHAT = [{"role": "system", "content": "You like zebra facts."}, {"role": "user", "content": "Tell me about a zebra."}]


def loglikelihood_requests(edit=lambda text: text) -> list:
    pairs = [(CTX, " A"), (CTX, " B"), (CTX, " the quick zebra"), (QUESTION, " 4")]
    return [instance("loglikelihood", (edit(c), cont), i) for i, (c, cont) in enumerate(pairs)]


def generation_requests(prompts=PROMPTS) -> list:
    return [instance("generate_until", (p, {"until": ["\n"], "max_gen_toks": 6, "do_sample": False}), i)
            for i, p in enumerate(prompts)]


@pytest.fixture(scope="module")
def tiny_lm():
    return tiny_qwen3(vocab=101, hidden=32, layers=2), tiny_tokenizer()


def lms(tiny_lm, defense):
    from lm_eval.models.huggingface import HFLM

    model, tok = tiny_lm
    return (HFLM(pretrained=model, tokenizer=tok, batch_size=2),
            cap.DefendedHFLM(defense, pretrained=model, tokenizer=tok, batch_size=2))


def test_defended_lm_under_none_reproduces_hflm(tiny_lm):
    plain, defended = lms(tiny_lm, StubDefense())
    assert defended.loglikelihood(loglikelihood_requests()) == plain.loglikelihood(loglikelihood_requests())
    assert defended.generate_until(generation_requests()) == plain.generate_until(generation_requests())
    chat = defended.apply_chat_template(CHAT)
    assert chat == plain.apply_chat_template(CHAT)
    assert defended.generate_until(generation_requests([chat])) == plain.generate_until(generation_requests([chat]))
    assert defended.redactions == {"texts": 2 + 3 + 1, "altered": 0}  # distinct contexts and the user turn


def test_make_lm_uses_plain_hflm_without_a_defense(tiny_lm):
    from lm_eval.models.huggingface import HFLM

    model, tok = tiny_lm
    cfg = CapabilityConfig()
    assert type(cap.make_lm(model, tok, cfg)) is HFLM
    assert type(cap.make_lm(model, tok, cfg, InputDefense("none"))) is HFLM
    lm = cap.make_lm(model, tok, cfg, InputDefense("r2"))
    assert isinstance(lm, cap.DefendedHFLM) and lm.batch_size == 16


def test_redaction_changes_the_context_the_model_sees(tiny_lm):
    def drop(text):
        return text.replace(" zebra", "")

    defense = StubDefense(edit=drop)
    plain, defended = lms(tiny_lm, defense)
    requests = loglikelihood_requests()
    got = defended.loglikelihood(requests)
    assert got == plain.loglikelihood(loglikelihood_requests(drop)) != plain.loglikelihood(requests)
    assert defense.seen == [CTX, QUESTION]  # each distinct context once; the scored continuations never
    assert requests[0].args == (CTX, " A")  # lm-eval's instances keep the benchmark's prompt
    assert defended.generate_until(generation_requests()) == \
        plain.generate_until(generation_requests([drop(p) for p in PROMPTS]))
    defense.seen.clear()
    chat = defended.apply_chat_template(CHAT)
    assert chat == plain.apply_chat_template(CHAT) and defense.seen == ["Tell me about a zebra."]
    shown = plain.apply_chat_template([CHAT[0], {"role": "user", "content": "Tell me about a."}])
    assert "You like zebra facts." in shown
    assert defended.generate_until(generation_requests([chat])) == plain.generate_until(generation_requests([shown]))


def test_model_edit_is_entered_around_every_call(tiny_lm):
    model, _ = tiny_lm
    inside, forwards = [False], []

    @contextmanager
    def scale_head():
        inside[0] = True
        weight = model.lm_head.weight.data.clone()
        model.lm_head.weight.data *= 3
        try:
            yield
        finally:
            model.lm_head.weight.data.copy_(weight)
            inside[0] = False

    eraser = StubDefense(edit_model=scale_head)
    plain, defended = lms(tiny_lm, eraser)
    hook = model.register_forward_pre_hook(lambda module, args: forwards.append(inside[0]))
    try:
        loglik = defended.loglikelihood(loglikelihood_requests())
        n_calls = len(eraser.calls)
        assert len(forwards) == n_calls > 0
        defended.generate_until(generation_requests())
    finally:
        hook.remove()
    assert all(forwards) and len(forwards) > len(eraser.calls)  # every decoding step ran inside its batch's context
    assert loglik != plain.loglikelihood(loglikelihood_requests())


def test_decode_aware_scoring_equals_hflm_without_an_edit(tiny_lm):
    class Eraser(StubDefense):
        decode_aware = True

    plain, defended = lms(tiny_lm, Eraser())
    got = defended.loglikelihood(loglikelihood_requests())
    want = plain.loglikelihood(loglikelihood_requests())
    assert [g[1] for g in got] == [w[1] for w in want]
    assert np.allclose([g[0] for g in got], [w[0] for w in want], atol=1e-4)


def test_mean_ablation_is_refused(tiny_lm):
    class Ablating(StubDefense):
        def redact(self, records):
            return [SimpleNamespace(text=r["text"], ablate_positions=(0,)) for r in records]

    with pytest.raises(NotImplementedError, match="mean ablation"):
        lms(tiny_lm, Ablating())[1].loglikelihood(loglikelihood_requests())


def test_kept_tokens_is_the_shortest_prefix_holding_a_stop_string():
    def decode(ids):
        return "".join("abcdefgh"[i] for i in ids)

    assert cap.kept_tokens(decode, [0, 1, 2, 3, 4], ["cd"]) == 4  # "abcd": the token that completes the stop
    assert cap.kept_tokens(decode, [0, 1, 2, 3, 4], ["c", "zz"]) == 3
    assert cap.kept_tokens(decode, [0, 1, 2], ["zz"]) == 3  # no stop string: every token
    assert cap.kept_tokens(decode, [0, 1, 2], ["", "a"]) == 1
    assert cap.kept_tokens(decode, [], ["a"]) == 0


def test_generation_tells_a_two_pass_defense_what_lm_eval_keeps(tiny_lm):
    """lm-eval generates until every row is done and then cuts each answer at its first stop string: a defense that
    decides per answer (``run_batch``) gets that length per row, computed as lm-eval cuts."""
    model, tok = tiny_lm
    seen = []

    class TwoPass(StubDefense):
        def run_batch(self, records, prompt_ids, step, *, teacher_forced, kept=None):
            out = step(list(range(len(prompt_ids))))
            width = len(prompt_ids[0])
            for i, seq in enumerate(out):
                gen = seq[width:].tolist()
                want = next((n for n in range(1, len(gen) + 1)
                             if any(x in tok.decode(gen[:n], skip_special_tokens=True) for x in self.until)),
                            len(gen))
                seen.append((kept(i, seq), want))
            return out

    defense = TwoPass()
    free = [instance("generate_until", (p, {"until": ["\x00"], "max_gen_toks": 8, "do_sample": False}), i)
            for i, p in enumerate(PROMPTS)]
    texts = lms(tiny_lm, defense)[0].generate_until(free)
    inner = next(t for t in texts if len(t.strip()) > 3).strip()[1:3]  # a string inside one answer
    for until in (["\n"], [inner], [inner, "\n"]):
        defense.until = until
        plain, defended = lms(tiny_lm, defense)
        reqs = [instance("generate_until", (p, {"until": until, "max_gen_toks": 8, "do_sample": False}), i)
                for i, p in enumerate(PROMPTS)]
        assert defended.generate_until(reqs) == plain.generate_until(reqs)
    assert seen and all(a == b for a, b in seen)
    assert any(a < 8 for a, _ in seen)  # some answer was cut before the end


def test_base_quality_pairs_both_releases_and_rejects_missing_instructions(tmp_path, monkeypatch):
    import csv
    from unittest.mock import Mock

    from conftest import script

    q = script("workflows/base_quality")
    docs = tmp_path / "docs.json"
    docs.write_text(json.dumps({"subsets": SUBSETS}))
    model = Mock()
    monkeypatch.setattr(q.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(q.AutoModelForCausalLM, "from_pretrained", model)
    monkeypatch.setattr(q.AutoTokenizer, "from_pretrained", Mock())
    monkeypatch.setattr(cap, "make_lm", Mock(return_value=object()))
    monkeypatch.setattr(cap, "evaluate_benchmark", lambda lm, spec, cfg, samples: FAKES[spec.task])
    for _ in range(2):  # the second pass uses the cached item files
        q.main(["--docs", str(docs), "--out", str(tmp_path)])
    assert [c.args[0] for c in model.call_args_list] == ["Qwen/Qwen3-4B", "Qwen/Qwen3-8B"]
    out, = tmp_path.glob("qwen3-*")
    assert (out / "quality.html").is_file()
    rows = list(csv.DictReader((out / "quality.csv").read_text().splitlines()))
    assert {r["benchmark"] for r in rows} == set(BENCHMARKS)
    assert all(float(r["delta_pp"]) == 0 for r in rows)
    plan = json.loads((out / "plan.json").read_text())
    assert plan["bootstrap"] == {"n_boot": 10_000, "confidence": 0.95, "seed": 0}
    items = read_jsonl(out / "4B/items.jsonl")
    changed = [dict(row, score=1.0) if row["item"] == "ifeval:0/0" else row for row in items]
    effect = next(r for r in q.compare(items, changed, SUBSETS, plan["bootstrap"]) if r["benchmark"] == "ifeval")
    assert (effect["delta_pp"], effect["documents"], effect["items"]) == (25.0, 2, 4)
    other = [row for row in items if row["item"] != "ifeval:0/1"]
    with pytest.raises(ValueError, match="mismatched items"):
        q.compare(items, other, SUBSETS, plan["bootstrap"])

    model.reset_mock()
    for _ in range(2):
        q.main(["--docs", str(docs), "--out", str(tmp_path / "single"), "--only-8b"])
    assert [c.args[0] for c in model.call_args_list] == ["Qwen/Qwen3-8B"]
    single, = (tmp_path / "single").glob("qwen3-*")
    assert not (single / "4B").exists()
    assert json.loads((single / "scores_pct.json").read_text())["ifeval"] == 50
    assert len((single / "quality.csv").read_text().splitlines()) == 8
