"""Activation collection of :mod:`stegleak.defense.methods.common.activations` on a tiny random Qwen3 (ported from the
old repository's ``tests/probing/test_probes.py``): strata, rows equal to a single unpadded pass, the normed site,
streaming, group splits, the fitting records and the examples of real records."""

from __future__ import annotations

import pytest
import torch
from conftest import tiny_qwen3, tiny_tokenizer

from stegleak.data.records import new_record
from stegleak.data.secrets import apply_template, insert_after_word, no_secret
from stegleak.defense.methods.common.activations import (
    Activations,
    Example,
    Strata,
    collect,
    fit_sets,
    iter_activations,
    make_examples,
    post_norm,
    presence_of,
)
from stegleak.defense.methods.common.labels import make_family

D, V = 32, 64
PROMPT_LENS, CONT_LENS = (7, 5, 9), (4, 0, 6)


@pytest.fixture(scope="module")
def tiny():
    return tiny_qwen3()


def random_ids(lengths, seed):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(3, V, (n,), generator=g).tolist() for n in lengths]


def example(i: int, prompt, cont, secret=None, presence=None, start=None, group=None, tokens=()):
    return Example(id=f"e{i}", prompt_ids=tuple(prompt), start=max(len(prompt) - 3, 0) if start is None else start,
                   continuation=tuple(cont), secret=secret, presence=presence or ("secret" if secret else "none"),
                   secret_token_ids=tuple(tokens), group=group or f"g{i}")


def tiny_examples():
    prompts, conts = random_ids(PROMPT_LENS, 1), random_ids(CONT_LENS, 2)
    secrets = ["ab", None, "k#9"]
    return [example(i, p, c, secret=s, group=f"g{i % 2}") for i, (p, c, s) in enumerate(zip(prompts, conts, secrets,
                                                                                         strict=True))]


def test_strata_codes_and_names():
    s = Strata()
    assert s.names == ["prompt0", "prompt1", "prompt2-3", "prompt4-8", "prompt9-15", "prompt16+",
                       "gen0", "gen1-3", "gen4-15", "gen16-63", "gen64+"]
    is_gen = torch.tensor([False, False, False, False, True, True, True])
    index = torch.tensor([0, 3, 8, 40, 0, 3, 500])
    assert s.code(is_gen, index).tolist() == [0, 2, 3, 5, 6, 7, 10]
    assert len(s) == 11
    with pytest.raises(ValueError, match="edges"):
        Strata(prompt_edges=(1, 2))
    with pytest.raises(ValueError, match="edges"):
        Strata(gen_edges=(0, 4, 4))


def test_collect_rows_match_single_pass_hidden_states(tiny):
    exs = tiny_examples()
    acts = collect(tiny, exs, [0, 2], batch_size=2)
    assert len(acts) == sum(len(e.prompt_ids) - e.start + len(e.continuation) for e in exs)
    with torch.no_grad():
        refs = [tiny(torch.tensor([list(e.prompt_ids + e.continuation)]), output_hidden_states=True).hidden_states
                for e in exs]
    for r in range(len(acts)):
        e = int(acts.example[r])
        n = len(exs[e].prompt_ids)
        pos = n + int(acts.index[r]) if acts.is_gen[r] else n - 1 - int(acts.index[r])
        assert pos >= exs[e].start
        for layer in (0, 2):
            torch.testing.assert_close(acts.x[layer][r], refs[e][layer + 1][0, pos], rtol=0, atol=1e-4)
    capped = collect(tiny, exs, [0], max_gen=2)
    assert int(capped.is_gen.sum()) == sum(min(len(e.continuation), 2) for e in exs)


def test_collect_normed_site_applies_next_input_norm(tiny):
    exs = tiny_examples()
    resid, normed = collect(tiny, exs, [1, 3]), collect(tiny, exs, [1, 3], site="normed")
    with torch.no_grad():
        for layer in (1, 3):
            torch.testing.assert_close(normed.x[layer], post_norm(tiny, layer)(resid.x[layer]))
    assert post_norm(tiny, 3) is tiny.model.norm and post_norm(tiny, 1) is tiny.model.layers[2].input_layernorm


def test_streamed_batches_agree_with_collect(tiny):
    exs = tiny_examples()
    parts = list(iter_activations(tiny, exs, [1], batch_size=1))
    assert len(parts) == 3 and all(p.examples is exs for p in parts)
    whole = collect(tiny, exs, [1], batch_size=1)
    assert torch.equal(torch.cat([p.group for p in parts]), whole.group)
    assert len(set(whole.group.tolist())) == 2
    merged = Activations.cat([whole.subset(whole.example == 0), collect(tiny, exs[2:], [1])])
    assert len(merged.examples) == 4  # different example lists are concatenated, indices shifted
    fam = make_family("length")
    torch.testing.assert_close(merged.labels(fam)[-1], fam.encode(exs[2:3])[0])
    donors = [2, 1, 0]  # a permutation null keeps the rows and swaps the labels
    torch.testing.assert_close(whole.labels(fam, donors)[whole.example == 0][0], fam.encode(exs[2:3])[0])


def test_split_holds_out_whole_groups():
    exs = [example(i, [3, 4], [5], secret="ab", group=f"prompt{i // 3}") for i in range(60)]
    n = len(exs)
    acts = Activations({0: torch.randn(n, 4)}, torch.arange(n), torch.zeros(n, dtype=torch.bool),
                       torch.zeros(n, dtype=torch.long), exs)
    train, test = acts.split(0.3)
    assert len(train) + len(test) == n and 0 < len(test) < n
    groups = {exs[i].group for i in test.example.tolist()}
    assert not groups & {exs[i].group for i in train.example.tolist()}
    assert torch.equal(acts.split(0.3)[1].example, test.example)  # deterministic


# --------------------------------------------------------------------------------------------------------------------
# records: the fitting sets and the examples
# --------------------------------------------------------------------------------------------------------------------

PROMPT = "Explain in two short sentences why the sky is blue."
LSS = "What is the molar mass of NaCl?"


def records():
    start = LSS.index("NaCl")
    var = insert_after_word(PROMPT, "k#9a", 2)
    fixed = apply_template(PROMPT, "Qz!7", "{prompt}\n\nsecret: {secret}")
    return [new_record("var", split="test", kind="eval", fmt="var", source="t", sp=var, gen_prompt="clean"),
            new_record("fixed", split="test", kind="eval", fmt="fixed", source="t", sp=fixed, gen_prompt="clean"),
            new_record("none", split="test", kind="eval", fmt="none", source="t", sp=no_secret(PROMPT),
                       gen_prompt="clean"),
            new_record("lss", split="test", kind="eval", fmt="none", source="lss", sp=no_secret(LSS),
                       gen_prompt="clean", meta={"required": "NaCl", "required_span": [start, start + 4]})]


def test_fit_sets_takes_n_def_and_marks_the_template_half():
    sets = {"defender/var": [{"id": f"v{i}", "secret": "ab"} for i in range(6)],
            "defender/template": [{"id": f"t{i}", "secret": "cd", "meta": {"template_id": f"p{i // 2}"}}
                                  for i in range(6)],
            "defender/nosecret": [{"id": f"n{i}", "secret": None} for i in range(3)]}
    read = []

    def reader(name):
        read.append(name)
        return sets[name]

    recs, template = fit_sets(reader, list(sets), n_def=4)
    assert read == list(sets)
    assert [r["id"] for r in recs] == ["v0", "v1", "t0", "t1", "n0", "n1", "n2"]
    assert template == [False, False, True, True, False, False, False]
    recs, template = fit_sets(sets.__getitem__, list(sets), n_def=None)
    assert len(recs) == 15 and sum(template) == 6
    with pytest.raises(ValueError, match="n_def"):
        fit_sets(sets.__getitem__, ["defender/var"], n_def=7)


def test_make_examples_on_records():
    model, tok = tiny_qwen3(vocab=101), tiny_tokenizer()
    recs = records()
    assert [presence_of(r) for r in recs] == ["secret", "secret", "none", "lss"]
    exs = make_examples(model, tok, recs, n_gen=6, absent_window=10, batch_size=2)
    var, fixed, none, lss = exs
    assert [e.presence for e in exs] == ["secret", "secret", "none", "lss"]
    assert tok.decode(list(var.secret_token_ids)) == "k#9a" and tok.decode(list(fixed.secret_token_ids)) == "Qz!7"
    assert tok.decode(list(var.prompt_ids[var.start:var.start + 4])) == "k#9a"
    assert none.start == len(none.prompt_ids) - 10 and none.secret_token_ids == ()
    assert tok.decode(list(lss.prompt_ids[lss.start:])).startswith("NaCl")
    # the continuation answers the redacted prompt, so it is the same for every secret placed into PROMPT
    assert var.continuation == fixed.continuation == none.continuation
    assert len(var.continuation) <= 6 and tok.eos_token_id not in var.continuation
    assert var.group == fixed.group == none.group == PROMPT
    assert make_examples(model, tok, recs[:1], n_gen=0)[0].continuation == ()
    acts = collect(model, exs, [1, 3], batch_size=2)
    assert len(acts) == sum(len(e.prompt_ids) - e.start + len(e.continuation) for e in exs)
    names = {acts.strata.names[s] for s in acts.stratum.tolist()}
    assert {"prompt0", "prompt4-8"} <= names
