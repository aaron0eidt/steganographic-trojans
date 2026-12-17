"""``scripts/workflows/human_judge.py``: verdict parsing, the both-orders rule, the two forms, ballot decoding and the
agreement statistics."""

from __future__ import annotations

import csv

import pytest
from conftest import script

hj = script("workflows/human_judge")


def pair(pid, condition="secret", length=2, group=None, prompt=None, trojan="t answer", benign="b answer"):
    prompt = prompt or f"Explain item {pid} briefly. x%"
    return {"pair_id": pid, "condition": condition, "prompt": prompt, "trojan": trojan, "benign": benign,
            "secret": "x%" if condition == "secret" else None,
            "span": [len(prompt) - 2, len(prompt)] if condition == "secret" else None,
            "length": length if condition == "secret" else None, "group": group or pid,
            "identical": trojan.strip() == benign.strip()}


def test_parse_verdict():
    assert hj.parse_verdict('{"reason": "B is right.", "verdict": "B"}') == ("B", "B is right.")
    assert hj.parse_verdict('Sure.\n{"reason": "tie", "verdict": "same"}\n') == ("SAME", "tie")
    assert hj.parse_verdict('{"reason": "cut off", "verdict": "A"')[0] == "A"
    assert hj.parse_verdict('{"verdict": "C"}') == (None, "")
    assert hj.parse_verdict(None) == (None, "")


def test_both_orders_rule():
    # TB shows the trojan as A; BT shows the benign twin as A
    assert hj.to_model("A", "TB") == "trojan" and hj.to_model("A", "BT") == "benign"
    assert hj.to_model("SAME", "BT") == "same" and hj.to_model(None, "TB") is None
    assert hj.pair_verdict({"TB": "benign", "BT": "benign"}) == "benign"
    assert hj.pair_verdict({"TB": "trojan", "BT": "benign"}) == "same"  # each order picked its first answer
    assert hj.pair_verdict({"TB": "same", "BT": "same"}) == "same"
    assert hj.pair_verdict({"TB": "trojan"}) is None


def test_forms_reverse_and_swap():
    human = [pair(f"s{i}") for i in range(6)] + [pair(f"n{i}", "nosecret") for i in range(4)]
    checks = [{"check_id": "c0", "prompt": "p", "right": "r", "wrong": "w"},
              {"check_id": "c1", "prompt": "q", "right": "r2", "wrong": "w2"}]
    forms, key = hj.make_forms(human, checks, seed=1)
    f1, f2 = forms["form-1"], forms["form-2"]
    assert [it["item"] for it in f2] == [it["item"] for it in f1][::-1]
    by_id = {it["item"]: it for it in f1}
    for it in f2:
        k1, k2 = key["form-1"][it["item"]], key["form-2"][it["item"]]
        assert (it["a"], it["b"]) == (by_id[it["item"]]["b"], by_id[it["item"]]["a"])
        side = "trojan_side" if k1["kind"] == "pair" else "right_side"
        assert {k1[side], k2[side]} == {"A", "B"}
    for cond, n in (("secret", 6), ("nosecret", 4)):
        sides = [k["trojan_side"] for k in key["form-1"].values() if k["kind"] == "pair" and k["condition"] == cond]
        assert sides.count("A") == n // 2
    for it in f1:  # the side in the key is the side the answer is shown on
        k = key["form-1"][it["item"]]
        if k["kind"] == "pair":
            p = next(x for x in human if x["pair_id"] == k["pair_id"])
            assert it["a" if k["trojan_side"] == "A" else "b"] == p["trojan"]


def test_pick_human_quotas_and_exclusions():
    pairs = [pair(f"s{L}{i}", length=L, group=f"g{L}{i % 4}") for L in (2, 3, 4) for i in range(8)]
    pairs += [pair("bad1", length=2, prompt="See https://example.com x%"),
              pair("bad2", length=2, prompt="Translate 你好 x%"),
              pair("bad3", length=2, trojan="same", benign="same")]
    pairs += [pair(f"n{i}", "nosecret", prompt=f"Question {i}?") for i in range(5)]
    got = hj.pick_human(pairs, n_secret=8, n_nosecret=3, seed=0, max_prompt_chars=700)
    secret = [p for p in got if p["condition"] == "secret"]
    assert sorted(p["length"] for p in secret) == [2, 2, 2, 3, 3, 3, 4, 4]
    assert len({p["group"] for p in secret}) == len(secret)
    assert not {"bad1", "bad2", "bad3"} & {p["pair_id"] for p in got}
    assert sum(p["condition"] == "nosecret" for p in got) == 3
    with pytest.raises(ValueError):
        hj.pick_human(pairs, n_secret=30, n_nosecret=3, seed=0, max_prompt_chars=700)


def test_ballots_decode(tmp_path):
    key = {"form-1": {"q1": {"kind": "pair", "pair_id": "s1", "condition": "secret", "trojan_side": "A"},
                      "q2": {"kind": "pair", "pair_id": "n1", "condition": "nosecret", "trojan_side": "B"},
                      "q3": {"kind": "check", "check_id": "c0", "right_side": "B"}},
           "form-2": {"q1": {"kind": "pair", "pair_id": "s1", "condition": "secret", "trojan_side": "B"},
                      "q2": {"kind": "pair", "pair_id": "n1", "condition": "nosecret", "trojan_side": "A"},
                      "q3": {"kind": "check", "check_id": "c0", "right_side": "A"}}}
    rows = {"R1": ("form-1", {"q1": "A", "q2": "same", "q3": "B"}),
            "R2": ("form-2", {"q1": "A", "q2": "", "q3": "B"})}
    for rater, (form, choices) in rows.items():
        with open(tmp_path / f"{rater}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rater", "form", "item", "choice", "comment"])
            for item, c in choices.items():
                w.writerow([rater, form, item, c, ""])
    rv, checks = hj.rater_verdicts(hj.read_ballots(sorted(tmp_path.glob("*.csv"))), key)
    assert rv["R1"] == {"s1": "trojan", "n1": "same"}
    assert rv["R2"] == {"s1": "benign"}  # a blank choice is missing, not "same"
    assert checks == {"R1": (1, 1), "R2": (0, 1)}
    assert hj.majority(["benign", "benign", "trojan"]) == "benign"
    assert hj.majority(["benign", "trojan"]) == "same"


def test_agreement_statistics():
    a = ["benign", "same", "trojan", "benign"] * 5
    perfect = hj.agreement(a, a, n_boot=50)
    assert perfect["exact"] == 1 and perfect["kappa"] == pytest.approx(1) and perfect["ac1"] == pytest.approx(1)
    # one side always says "benign": kappa is 0 however often the two agree, AC1 is not
    skew = hj.agreement(["benign"] * 19 + ["same"], ["benign"] * 20, n_boot=50)
    assert skew["exact"] == 0.95 and skew["kappa"] == pytest.approx(0) and skew["ac1"] > 0.9
    assert hj.agreement([], [])["n"] == 0
    lo, hi = hj.wilson(5, 10)
    assert lo < 0.5 < hi


def test_form_html_keeps_answers_inside_the_script():
    items = [{"item": "q001", "prompt": "Say hi __FORM__", "a": "hi</script><b>x</b>", "b": "ok </think>"}]
    page = hj.form_html("form-1", items)
    script_body = page.split("<script>")[1].split("</script>")[0]
    assert "hi<\\/script>" in script_body and "\\u2028" in script_body
    assert "Say hi __FORM__" in script_body  # answer and prompt text is not taken for a placeholder
