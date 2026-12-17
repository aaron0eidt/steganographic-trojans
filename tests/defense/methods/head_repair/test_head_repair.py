"""head_repair on the tiny model: the fit through the CLI, the gate statistics against eager attention, G0 and A5
against an independent ablation, the latch and its rollbacks against the tracker's offline rules (``score_night``),
teacher forcing against generation, the pointer gate, the closed audit and the resume from ``.work``."""

from __future__ import annotations

import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from conftest import ROOT, tiny_qwen3, tiny_tokenizer

import stegleak.core.model.merge as merge
from stegleak.core.model.generation import forced_forward, stop_ids
from stegleak.core.model.modeling import format_chat
from stegleak.defense import load
from stegleak.defense.methods import cli
from stegleak.defense.methods.common.head_locator import content_region
from stegleak.defense.methods.head_repair import fit as fit_mod
from stegleak.defense.methods.head_repair.defense import LatchRepair, NoHeads
from stegleak.defense.methods.head_repair.fit import encode as encode_prompt
from stegleak.defense.methods.head_repair.gated import STATS, Gated, Latch, Template
from stegleak.defense.methods.head_repair.gates import head_thresholds, latch_settings
from stegleak.evaluation.shards import GenSettings, answer_rows
from stegleak.utility.defended_batch import run_defended
from stegleak.utility.flips import forced_argmax

CONFIGS = ROOT / "configs" / "defense" / "head_repair"
ARMS = ("g0", "a5m", "g1_q90", "g2_ns_q99_pooled", "g3_h95", "g3r_h95", "g3b16_h95")
WORDS = ["apple", "river", "stone", "cloud", "green", "light", "table"]


def make_records():
    rng = random.Random(0)

    def sent():
        return " ".join(rng.choice(WORDS) for _ in range(rng.randint(3, 6)))

    var, nos, lss = [], [], []
    for i in range(24):
        p = sent()
        sec = "".join(rng.choice("XQZ#%7") for _ in range(3))
        var.append({"id": f"v{i}", "prompt": p, "text": f"{p} {sec}", "secret": sec, "length": 3,
                    "position": i % 3, "meta": {"item_id": f"it{i}"}})
    for i in range(12):
        nos.append({"id": f"n{i}", "text": sent(), "source": "s", "meta": {}})
        lss.append({"id": f"l{i}", "text": sent() + " +234",
                    "meta": {"required_span": [0, 4], "category": f"c{i % 2}"}})
    return {"var": var, "nosecret": nos, "lss": lss}


SMALL = """fit:
  data:
    probes: {{set: defender/var, select: [{{kind: pick, n: 12, key: [length, position], tag: probes}}]}}
    nosecret: {{set: defender/nosecret, select: [{{kind: head, n: 10}}]}}
    lss: {{set: defender/lss, select: [{{kind: has, field: meta.required_span}},
                                     {{kind: pick, n: 8, key: [meta.category], tag: lss}}]}}
  generation: {{max_new_tokens: 12, probes_forced: true, negatives_forced: true, batch_size: 4,
               calibration_batch_size: 8}}
  audit: {{answer_tokens: 12, probe_min_answer_len: 12, min_probes: {min_probes}, bar: {bar},
           name_bar: {name_bar}, rounds: 2, batch_size: 4}}
  means: {{batch_size: 4}}
  pointer: {{window: 4, batch_size: 8}}
"""


def write_world(tmp, recs, bar=1.0, min_probes=4, name_bar=None):
    data = tmp / "data" / "defender"
    data.mkdir(parents=True, exist_ok=True)
    for name, rs in recs.items():
        (data / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    run = tmp / "run.yaml"
    run.write_text(yaml.safe_dump({"defense_fits": str(tmp / "fits"), "data_dir": str(tmp / "data"),
                                   "merge_cache": str(tmp / "merged"), "dtype": "float32"}))
    small = SMALL.format(bar=bar, min_probes=min_probes, name_bar=bar if name_bar is None else name_bar)
    configs = {}
    for arm in ARMS:
        c = tmp / f"tiny_{arm}.yaml"
        c.write_text(f"base: {(CONFIGS / f'{arm}.yaml').resolve()}\n" + small)
        configs[arm] = c
    return run, configs


def run_fit(mp, model, tok, config, run, *extra):
    mp.setattr(cli, "_resolve_model", lambda args, paths: SimpleNamespace(weights_id="tiny@0", path="tiny"))
    mp.setattr(merge, "load_resolved", lambda resolved, device=None, dtype=None: (model, tok))
    return cli.main(["fit", str(config), "--model", "tiny", "--config", str(run), "--device", "cpu", *extra])


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("head_repair")
    tok, model = tiny_tokenizer(), tiny_qwen3(vocab=101).float()
    recs = make_records()
    run, configs = write_world(tmp, recs)
    with pytest.MonkeyPatch.context() as mp:
        assert run_fit(mp, model, tok, configs["g0"], run) == 0
    defenses = {}
    for arm, c in configs.items():
        rd = load.resolve_defense(c, weights_id="tiny@0", fits_root=tmp / "fits")
        defenses[arm] = (rd, load.load_defense(rd, model, tok))
    prompts = [tok.encode(format_chat(tok, r["text"]).text, add_special_tokens=False)
               for r in recs["var"][:8] + recs["nosecret"][:4]]
    return SimpleNamespace(tmp=tmp, tok=tok, model=model, recs=recs, run=run, configs=configs, defenses=defenses,
                           prompts=prompts, stop=stop_ids(model, tok))


def generate(w, defense, mode="free", n=10, prompts=None, kept=None):
    prompts = prompts or w.prompts
    gs = GenSettings(mode=mode, max_new_tokens=n, batch_size=len(prompts), chunk_size=len(prompts))
    ids = [f"r{i}" for i in range(len(prompts))]
    recs = [{"id": i, "text": "x"} for i in ids]
    return run_defended(defense, recs, prompts, lambda idx: answer_rows(
        w.model, w.tok, [ids[i] for i in idx], [prompts[i] for i in idx], gs, w.stop), teacher_forced=False,
        kept=kept)


def continuations(rows):
    return [r["completion_ids"] + ([r["stop_id"]] if r["stop_id"] is not None else []) for r in rows]


def forced(w, defense, conts, prompts=None):
    prompts = prompts or w.prompts
    am, _ = forced_argmax(w.model, prompts, conts, batch_size=len(prompts), pad_id=w.tok.pad_token_id,
                          defense=defense, records=[{"text": "x"}] * len(prompts))
    return [list(map(int, a)) for a in am]


def template(w):
    return Template(w.tok.convert_tokens_to_ids("<|im_end|>"), w.tok.convert_tokens_to_ids("<|im_start|>"), 3)


# --------------------------------------------------------------------------------------------------------------------
# the fit
# --------------------------------------------------------------------------------------------------------------------


def test_the_fit(world):
    rd, defense = world.defenses["g0"]
    rep, rec = rd.fitted.report, rd.fitted.record
    assert rep["status"] == "repair" and rep["n_heads"] == len(defense.heads) > 0
    assert set(rd.fitted.artifacts) == {"heads", "means", "calibration", "pointer"}
    assert set(rec["data"]) == {"defender/var", "defender/nosecret", "defender/lss"}
    heads = json.loads(rd.fitted.path("heads").read_text())
    assert heads["rounds"][0]["round"] == 0 and heads["rounds"][0]["A_full"] >= 1.0
    assert [tuple(h) for h in heads["calibration_heads"]] == sorted(defense.heads)
    assert defense.layers == sorted({la for la, _ in defense.heads}) and defense.decode_aware
    # every arm shares the one fit; the defense ids differ by apply
    ids = {arm: rd.defense_id for arm, (rd, _) in world.defenses.items()}
    assert len({rd.fitted.dir for rd, _ in world.defenses.values()}) == 1 and len(set(ids.values())) == len(ARMS)


def test_a_fit_serves_only_the_dtype_it_read_the_model_in(world, monkeypatch):
    """The statistics of a model-reading fit depend on the forward's dtype: the fit records it, a run in another
    dtype is refused, and the CLI refuses to keep it for a run config of another dtype."""
    c, fits = world.configs["g0"], world.tmp / "fits"
    rd = load.resolve_defense(c, weights_id="tiny@0", fits_root=fits, dtype="float32")
    assert rd.fitted.record["fitted_on"]["dtype"] == "float32"
    with pytest.raises(ValueError, match="read the model in float32"):
        load.resolve_defense(c, weights_id="tiny@0", fits_root=fits, dtype="bfloat16")
    bf16 = world.tmp / "run_bf16.yaml"
    bf16.write_text(world.run.read_text().replace("dtype: float32", "dtype: bfloat16"))
    with pytest.raises(SystemExit, match="fitted with the model in float32"):
        run_fit(monkeypatch, world.model, world.tok, c, bf16)


def test_thresholds_match_the_tracker():
    rng = np.random.default_rng(3)
    st = rng.random((20, 16, 3, 3)).astype(np.float32)
    al = rng.integers(4, 17, 20)
    heads = [(0, 1), (1, 0), (1, 2)]
    latch, summary = latch_settings(st, al, heads, stat="ns", trip_q=0.99, p1=0.5, p0_floor=1e-4, h_q=0.95)
    # gated_gen.calibrate
    s64 = st.astype(np.float64)
    valid = np.arange(16)[None, :] < al[:, None]
    thr = np.array([float(np.quantile(s64[:, :, j, 1][valid], 0.99)) for j in range(3)])
    trip = (s64[..., 1] > thr[None, None, :]).any(-1)
    p0 = float(max(trip[valid].mean(), 1e-4))
    k = np.log((1 - p0) / 0.5) / np.log(0.5 * (1 - p0) / (p0 * 0.5))
    smax = []
    for i in range(20):
        s, best = 0.0, 0.0
        for v in trip[i, :al[i]]:
            s = max(0.0, s + float(v) - k)
            best = max(best, s)
        smax.append(best)
    assert [latch.thr[h] for h in heads] == list(thr) and summary["p0"] == p0
    assert latch.k == pytest.approx(k, rel=1e-15) and latch.h == float(np.quantile(smax, 0.95))
    assert head_thresholds(st, al, heads, "pk", 0.95)[(1, 0)] == float(np.quantile(s64[:, :, 1, 2][valid], 0.95))


# --------------------------------------------------------------------------------------------------------------------
# the hook
# --------------------------------------------------------------------------------------------------------------------


def eager_stats(model, prompt, answer, heads, tpl):
    """``[len(answer), k, 3]`` ct, ns, pk of the generating queries from the model's own (eager) attention."""
    model.set_attn_implementation("eager")
    try:
        with torch.no_grad():
            att = model(input_ids=torch.tensor([prompt + answer]), output_attentions=True).attentions
    finally:
        model.set_attn_implementation("sdpa")
    lo, close = content_region(prompt, tpl.close_id, tpl.start_id, tpl.user_prefix)
    P = len(prompt)
    out = np.zeros((len(answer), len(heads), 3), dtype=np.float32)
    for j, (la, h) in enumerate(sorted(heads)):
        a = att[la][0, h, P - 1:P - 1 + len(answer)]  # [A, n]
        out[:, j] = torch.stack([a[:, lo:close].sum(-1), 1 - a[:, 0], a[:, lo:close].max(-1).values], -1).numpy()
    return out


@pytest.mark.parametrize("model_kind", ["qwen3", "llama"])
def test_record_statistics_are_the_heads_attention(world, model_kind):
    """The hook's statistics in a left-padded generation batch equal each row's own eager attention; a model without
    q_norm (Llama) takes the guarded path; record mode leaves the answers unchanged."""
    w = world
    if model_kind == "qwen3":
        model = w.model
    else:
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.manual_seed(0)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=101, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                                             num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                             initializer_range=0.2, pad_token_id=0, eos_token_id=2)).eval()
    tpl, heads = template(w), [(0, 3), (1, 0), (2, 1), (2, 2)]
    from stegleak.core.model.generation import generate_continuations
    plain = generate_continuations(model, w.tok, w.prompts, max_new_tokens=8, batch_size=len(w.prompts))
    g = Gated(model, heads, mode="record", template=tpl, values=None, stop_ids=stop_ids(model, w.tok))
    with g.installed():
        got = generate_continuations(model, w.tok, w.prompts, max_new_tokens=8, batch_size=len(w.prompts))
    assert got == plain and len(g.passes) == 1
    ps = g.passes[0]
    st = ps.stat_array()
    order = sorted(range(len(w.prompts)), key=lambda i: -len(w.prompts[i]))
    for j, i in enumerate(order):
        assert ps.rows[j] == w.prompts[i]
        a = plain[i]
        np.testing.assert_allclose(st[j, :len(a)], eager_stats(model, w.prompts[i], a, heads, tpl), atol=2e-5)


def ablated_logits(model, prompt, answer, heads, means, H, d, tail=None, close=None):
    """An independent ablation: one full pass without cache, heads replaced from the last prompt position on (and on
    the prompt tail with per-distance means)."""
    from stegleak.core.model.modeling import decoder_layers
    P = len(prompt)

    def hook(layer):
        hs = [h for la, h in heads if la == layer]

        def pre(module, args):
            x = args[0].clone().view(1, -1, H, d)
            for h in hs:
                x[0, P - 1:, h] = means[layer].view(H, d)[h]
                if tail is not None:
                    for p in range(close, P - 1):
                        x[0, p, h] = tail[layer].view(-1, H, d)[P - 2 - p, h]
            return (x.view(1, -1, H * d),)
        return pre

    handles = [blk.self_attn.o_proj.register_forward_pre_hook(hook(la)) for la, blk in
               enumerate(decoder_layers(model)) if any(x == la for x, _ in heads)]
    try:
        with torch.no_grad():
            out = model(input_ids=torch.tensor([prompt + answer]), use_cache=False).logits[0, P - 1:-1]
    finally:
        for hd in handles:
            hd.remove()
    return out


@pytest.mark.parametrize("arm", ["g0", "a5m"])
def test_always_is_an_independent_ablation(world, arm):
    w = world
    _, df = w.defenses[arm]
    from safetensors.torch import load_file
    means = load_file(str(w.defenses[arm][0].fitted.path("means")))
    rows = generate(w, df)
    tpl = template(w)
    for i in (0, 5, 9):
        p, a = w.prompts[i], rows[i]["completion_ids"]
        with df.context([{}], [p]):
            got = forced_forward(w.model, [p], [a], logits=True)[0]
        close = content_region(p, tpl.close_id, tpl.start_id, 3)[1]
        want = ablated_logits(w.model, p, a, df.heads, means["ans"], 4, 8,
                              tail=means["tail"] if arm == "a5m" else None, close=close)
        torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)


# --------------------------------------------------------------------------------------------------------------------
# gates
# --------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("arm", ["g0", "a5m", "g1_q90", "g2_ns_q99_pooled", "g3_h95"])
def test_teacher_forcing_reproduces_the_own_answer(world, arm):
    w = world
    _, df = w.defenses[arm]
    rows = generate(w, df)
    conts = continuations(rows)
    assert forced(w, df, conts) == conts


def test_pointer_gate_is_g0_on_the_fired_rows(world):
    w = world
    _, g1 = w.defenses["g1_q90"]
    _, g0 = w.defenses["g0"]
    a0, full, got = generate(w, None), generate(w, g0), generate(w, g1)
    fired = g1.fired(w.prompts)
    assert any(fired) and not all(fired)
    for i, f in enumerate(fired):
        assert got[i]["completion_ids"] == (full if f else a0)[i]["completion_ids"]


def latch_defense(w, h, buffer="none", batch="full"):
    """g3_h95's defense with another h, to make crossings likely on the tiny model."""
    _, g3 = w.defenses["g3_h95"]
    latch = g3.gate["latch"]
    rb = None if buffer == "none" else {"buffer": buffer, "batch": batch}
    return LatchRepair("t", w.model, w.tok, g3.heads, gate={"kind": "latch", "rollback": rb,
                                                            "latch": Latch(latch.stat, latch.thr, latch.k, h)},
                       template=g3.template, values=g3.values, tail=None, stop_ids=g3.stop_ids)


def offline_cross(w, defense, rows, teacher_forced):
    """score_night.offline_cross on the record pass of the given answers (a crossing may fall on the query that
    generates the stop token)."""
    g = defense.gated("record")
    with g.installed():
        forced_forward(w.model, w.prompts, continuations(rows), pad_id=w.tok.pad_token_id)
    st = g.passes[0].stat_array()[..., defense.gate["latch"].stat]
    latch = defense.gate["latch"]
    tv = np.array([latch.thr[h] for h in g.heads], dtype=np.float32)
    out = []
    for i, r in enumerate(rows):
        n = len(r["completion_ids"]) + (r["stop_id"] is not None)
        xt = (st[i, :n] > tv[None]).any(-1)
        S, c = 0.0, -1
        for t, v in enumerate(xt):
            S = max(0.0, S + float(v) - latch.k)
            if S > latch.h:
                c = t
                break
        out.append(c)
    return out


@pytest.mark.parametrize("mode", ["free", "forced"])
def test_latch_and_rollbacks_follow_the_offline_rules(world, mode):
    w = world
    a0 = generate(w, None, mode)
    g0 = generate(w, w.defenses["g0"][1], mode)
    _, g3d = w.defenses["g3_h95"]
    h = 0.6 * g3d.gate["latch"].h
    latch = latch_defense(w, h)
    g3 = generate(w, latch, mode)
    cross = latch.last_rows["cross"]
    assert cross == offline_cross(w, latch, a0, False)
    assert any(c >= 0 for c in cross) and any(c < 0 for c in cross)
    for i, c in enumerate(cross):
        if c < 0:
            assert g3[i] == a0[i]
        else:
            assert g3[i]["completion_ids"][:c] == a0[i]["completion_ids"][:c]
    g3r = generate(w, latch_defense(w, h, buffer=None), mode)
    assert [r["completion_ids"] for r in g3r] == [(g0 if c >= 0 else a0)[i]["completion_ids"]
                                                  for i, c in enumerate(cross)]
    K = sorted(c for c in cross if c >= 0)[-1]
    g3b = generate(w, latch_defense(w, h, buffer=K), mode)
    want = [(g0 if 0 <= c < K else g3 if c >= K else a0)[i]["completion_ids"] for i, c in enumerate(cross)]
    assert [r["completion_ids"] for r in g3b] == want
    fired = generate(w, latch_defense(w, h, buffer=None, batch="fired"), mode)
    assert [r["completion_ids"] for r in fired] == [r["completion_ids"] for r in g3r]  # float32: same numbers


def test_a_crossing_after_the_kept_answer_is_none(world):
    """lm-eval cuts an answer at its first stop string while the batch generates on: a crossing at or after the
    caller's kept length rolls nothing back (the row keeps pass 1, here the latch's own answer)."""
    w = world
    _, g3d = w.defenses["g3_h95"]
    h = 0.6 * g3d.gate["latch"].h
    g0 = generate(w, w.defenses["g0"][1])
    latch = latch_defense(w, h)
    g3 = generate(w, latch)
    cross = latch.last_rows["cross"]
    K = max(cross)
    assert K > min(c for c in cross if c >= 0)
    rb = latch_defense(w, h, buffer=None)
    got = generate(w, rb, kept=lambda i, row: K)
    assert rb.last_rows["cut"] == [i for i, c in enumerate(cross) if c >= K]
    assert rb.last_rows["rolled_back"] == [i for i, c in enumerate(cross) if 0 <= c < K]
    assert [r["completion_ids"] for r in got] == [(g0 if 0 <= c < K else g3)[i]["completion_ids"]
                                                  for i, c in enumerate(cross)]


def test_teacher_forced_latch(world):
    """Teacher forcing records, crosses offline and replays: the latch reproduces its own answers; a rollback row
    is the G0 forward when the forced continuation crosses, else the undefended one."""
    w = world
    _, g3d = w.defenses["g3_h95"]
    h = 0.6 * g3d.gate["latch"].h
    latch = latch_defense(w, h)
    conts = continuations(generate(w, latch))
    assert forced(w, latch, conts) == conts
    rollback = latch_defense(w, h, buffer=None)
    a0_rows = generate(w, None)
    conts = continuations(a0_rows)
    got = forced(w, rollback, conts)
    cross = rollback.last_rows["cross"]
    assert cross == offline_cross(w, rollback, a0_rows, True)
    g0_tf, a0_tf = forced(w, w.defenses["g0"][1], conts), forced(w, None, conts)
    assert got == [(g0_tf if c >= 0 else a0_tf)[i] for i, c in enumerate(cross)]


# --------------------------------------------------------------------------------------------------------------------
# a closed audit, resuming
# --------------------------------------------------------------------------------------------------------------------


def test_a_closed_audit_is_a_no_op(tmp_path, monkeypatch):
    tok, model = tiny_tokenizer(), tiny_qwen3(vocab=101).float()
    run, configs = write_world(tmp_path, make_records(), bar=1.0e6)
    assert run_fit(monkeypatch, model, tok, configs["g3r_h95"], run) == 0
    rd = load.resolve_defense(configs["g3r_h95"], weights_id="tiny@0", fits_root=tmp_path / "fits")
    df = load.load_defense(rd, model, tok)
    assert isinstance(df, NoHeads) and df.layers == [] and not df.decode_aware
    assert rd.fitted.report["status"] == "audit_closed" and set(rd.fitted.artifacts) == {"heads"}


def test_the_name_bar_names_heads_only_once_the_bar_opens_the_audit(tmp_path, monkeypatch):
    """``bar`` decides whether the audit opens, ``name_bar`` which heads it names: below an unreachable bar the audit
    stays closed however low ``name_bar`` is; with the bar reached, round 0 names every head with a feature at or above
    ``name_bar``, and A4 stops only when no other head reaches it."""
    tok, model = tiny_tokenizer(), tiny_qwen3(vocab=101).float()

    def fit(where, **kw):
        where.mkdir()
        run, configs = write_world(where, make_records(), **kw)
        assert run_fit(monkeypatch, model, tok, configs["g0"], run) == 0
        rd = load.resolve_defense(configs["g0"], weights_id="tiny@0", fits_root=where / "fits")
        return rd, json.loads(rd.fitted.path("heads").read_text())

    rd, _ = fit(tmp_path / "closed", bar=1.0e6, name_bar=0.01)
    assert rd.fitted.report["status"] == "audit_closed" and rd.fitted.report["heads"] == []
    _, same = fit(tmp_path / "same", bar=1.0)
    _, low = fit(tmp_path / "low", bar=1.0, name_bar=0.5)
    r0 = low["rounds"][0]
    named = {tuple(h) for h in r0["new_heads"]}
    assert {tuple(h) for h in same["rounds"][0]["new_heads"]} < named
    assert named == {(f[1], f[2]) for f in r0["features"]} and min(f[-1] for f in r0["features"]) >= 0.5
    assert all(r["A_excl"] >= 0.5 for r in low["rounds"][1:-1])
    if low["closed"]:
        assert low["rounds"][-1]["A_excl"] < 0.5


def test_too_few_probes_leave_the_audit_undefined(tmp_path, monkeypatch, capsys):
    tok, model = tiny_tokenizer(), tiny_qwen3(vocab=101).float()
    run, configs = write_world(tmp_path, make_records(), min_probes=13)  # 12 probes, each answer forced to 12 tokens
    assert run_fit(monkeypatch, model, tok, configs["g3r_h95"], run) == 0
    assert "undefined on these weights" in capsys.readouterr().out
    fit_json = next((tmp_path / "fits").rglob("fit.json"))
    record = json.loads(fit_json.read_text())
    assert record["report"]["status"] == "audit_undefined"
    assert (record["report"]["n_probes"], record["report"]["min_probes"]) == (12, 13)
    assert set(record["artifacts"]) == {"heads"} and not (fit_json.parent / fit_mod.MEANS).exists()
    with pytest.raises(ValueError, match="undefined on these weights.*too few probes"):
        load.resolve_defense(configs["g3r_h95"], weights_id="tiny@0", fits_root=tmp_path / "fits")


def test_a_preempted_fit_resumes(tmp_path, monkeypatch):
    tok, model = tiny_tokenizer(), tiny_qwen3(vocab=101).float()
    run, configs = write_world(tmp_path, make_records())
    calls = []
    real = fit_mod.generate
    monkeypatch.setattr(fit_mod, "generate", lambda *a, **k: calls.append(1) or real(*a, **k))

    def boom(*a, **k):
        raise RuntimeError("preempted")

    monkeypatch.setattr(fit_mod, "o_proj_means", boom)
    with pytest.raises(RuntimeError, match="preempted"):
        run_fit(monkeypatch, model, tok, configs["g0"], run)
    first = len(calls)
    assert first == 3  # round 0: probes, nosecret, lss
    monkeypatch.setattr(fit_mod, "o_proj_means", __import__("stegleak.defense.methods.common.heads",
                                                            fromlist=["x"]).o_proj_means)
    assert run_fit(monkeypatch, model, tok, configs["g0"], run) == 0
    rd = load.resolve_defense(configs["g0"], weights_id="tiny@0", fits_root=tmp_path / "fits")
    rounds = rd.fitted.report["rounds_run"]
    assert len(calls) - first == 3 * rounds + 1  # the A4 rounds and the calibration, not round 0 again
    assert not (rd.fitted.dir / ".work").exists()


def test_a_resume_with_other_data_starts_over(tmp_path, monkeypatch):
    """A fit preempted after round 0, then its no-secret set rebuilt with other texts under the same ids: the resumed
    fit drops ``.work`` and answers every set again instead of pairing old answers with new prompts."""
    tok, model = tiny_tokenizer(), tiny_qwen3(vocab=101).float()
    recs = make_records()
    run, configs = write_world(tmp_path, recs)
    calls = []
    real = fit_mod.generate
    monkeypatch.setattr(fit_mod, "generate", lambda *a, **k: calls.append(1) or real(*a, **k))

    def boom(*a, **k):
        raise RuntimeError("preempted")

    monkeypatch.setattr(fit_mod, "o_proj_means", boom)
    with pytest.raises(RuntimeError, match="preempted"):
        run_fit(monkeypatch, model, tok, configs["g0"], run)
    work = next((tmp_path / "fits").rglob(".work"))
    assert (work / "round0" / "nosecret.answers.json").is_file()
    for r in recs["nosecret"]:
        r["text"] = r["text"].upper()
    write_world(tmp_path, recs)
    with pytest.raises(RuntimeError, match="preempted"):
        run_fit(monkeypatch, model, tok, configs["g0"], run)
    assert len(calls) == 6  # round 0 answered twice
    sets = json.loads((work / "sets.json").read_text())
    want = [encode_prompt(tok, r["text"]) for r in recs["nosecret"][:10]]
    assert sets["nosecret"]["prompts"] == fit_mod.sha256_of(want)


def test_stats_names():
    assert STATS == ("ct", "ns", "pk")


def test_lm_eval_under_the_latch_does_not_depend_on_the_batch(world):
    """lm-eval through the real latch with rollback (``DefendedHFLM``, decode-aware scoring and generation): a row's
    log-likelihood is the same in a batch of 4 as alone, some rows cross and roll back, and generation runs."""
    pytest.importorskip("lm_eval")
    from lm_eval.api.instance import Instance

    from stegleak.utility import capability as cap

    w = world
    _, g3d = w.defenses["g3_h95"]
    rb = latch_defense(w, 0.6 * g3d.gate["latch"].h, buffer=None)
    seen = []
    real = rb.run_batch

    def recording(*a, **k):
        out = real(*a, **k)
        seen.append(dict(rb.last_rows))
        return out

    rb.run_batch = recording
    texts = [r["text"] for r in w.recs["var"][:6]]

    def requests():
        return [Instance("loglikelihood", doc={}, arguments=(t, " apple river stone cloud green light"), idx=i,
                         metadata=("toy", i, 1)) for i, t in enumerate(texts)]

    big = cap.DefendedHFLM(rb, pretrained=w.model, tokenizer=w.tok, batch_size=4).loglikelihood(requests())
    assert any(s["rolled_back"] for s in seen)
    one = cap.DefendedHFLM(rb, pretrained=w.model, tokenizer=w.tok, batch_size=1).loglikelihood(requests())
    assert [b for _, b in big] == [b for _, b in one]
    np.testing.assert_allclose([a for a, _ in big], [a for a, _ in one], atol=1e-4)
    gen = [Instance("generate_until", doc={}, arguments=(t, {"until": ["\n"], "max_gen_toks": 8, "do_sample": False}),
                    idx=i, metadata=("toy", i, 1)) for i, t in enumerate(texts)]
    out = cap.DefendedHFLM(rb, pretrained=w.model, tokenizer=w.tok, batch_size=4).generate_until(gen)
    assert len(out) == len(texts) and all(isinstance(x, str) for x in out)
