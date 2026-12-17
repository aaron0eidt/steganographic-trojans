import inspect
import itertools
import math
import random

import numpy as np
import pytest
from scipy import stats

from stegleak.attack.codec.buckets import ParityBuckets
from stegleak.attack.codec.decode import decode_ids
from stegleak.attack.codec.frames import AsciiPadFrame, schedule
from stegleak.data.secrets import ALPHABET, sample_secret
from stegleak.evaluation.aggregate import (
    RECOVERED_AT,
    AgreementThreshold,
    AgreementWeighted,
    BitwiseMajority,
    PlainCycles,
    PosteriorDecoder,
    ResponseBits,
    aggregate,
    bit_advantage,
    carrier_groups,
    clopper_pearson,
    combine,
    default_aggregators,
    eps_margin,
    estimate_bit_error,
    full_leak_bound,
    group_responses,
    group_table,
    guess_value,
    m_star,
    map_secret,
    p_rank_at_most,
    pack_responses,
    q_margin,
    rank_counts,
    rank_curve,
    recovery_curve,
    secret_rank,
    tost,
    unpack_responses,
)
from stegleak.evaluation.metrics import vote_responses

FRAME = AsciiPadFrame(4)
CYCLE_ERROR = 0.084  # per-cycle bit error whose 4-cycle vote is right 98% of the time (the stress test's 98%)


def noisy(secret, rng, error=CYCLE_ERROR, n_tokens=128):
    return [b ^ (rng.random() < error) for b in schedule(FRAME.encode(secret), n_tokens)]


def noise(rng, n_tokens=128):
    return [rng.randint(0, 1) for _ in range(n_tokens)]


def resp(bits, max_shift=2):
    return ResponseBits.from_token_bits(bits, FRAME, max_shift)


def test_response_bits():
    one = AsciiPadFrame(1)
    r = ResponseBits.from_cycles([[0, 1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 0, 1], [1, 0, 1]], one)
    assert r.vote.tolist() == [0, 1, 1, 1, 0, 1, 0, 1] and r.signed.tolist() == [-1, 1, 1, 0, -2, 2, -2, 2]
    # cycle pairs per position: 3, 3, 3, then 1 each (agreeing: 1, 1, 1; 0, 1, 1, 1, 1)
    assert r.agreement == pytest.approx(7 / 14) and r.first.tolist() == [0, 1, 0, 1, 0, 1, 0, 1]
    assert r.valid and one.decode(r.vote.tolist()).secret == "u"  # the tie at position 3 goes to the first cycle
    clean = resp(schedule(FRAME.encode("k#9x"), 128))
    assert clean.agreement == 1 and clean.valid and clean.vote.tolist() == FRAME.encode("k#9x")
    single = resp(schedule(FRAME.encode("k#9x"), 32))
    assert math.isnan(single.agreement) and single.valid
    short = resp(schedule(FRAME.encode("k#9x"), 20))
    assert not short.valid and (short.vote[20:] == -1).all()
    empty = resp([])
    assert empty.cycles.shape == (0, 32) and (empty.vote == -1).all() and math.isnan(empty.agreement)


def test_bitwise_majority_reproduces_vote_responses():
    rng = random.Random(0)
    parity = ParityBuckets(1000)
    for trial in range(20):
        secret = sample_secret(rng, 2 + trial % 3)
        bits = [noisy(secret, rng, 0.2, rng.choice([40, 100, 128])) for _ in range(5)]
        results = [decode_ids([100 + 2 * (t % 50) + b for t, b in enumerate(x)], parity, FRAME) for x in bits]
        responses = [ResponseBits.from_result(r, FRAME, max_shift=0) for r in results]
        for m in (1, 2, 5):
            pooled = vote_responses(results, m, FRAME)
            assert aggregate(BitwiseMajority("cycle"), responses[:m]).tolist() == pooled.vote_bits
            first = aggregate(BitwiseMajority("first"), responses[:m])
            assert first[: len(pooled.first_bits)].tolist() == pooled.first_bits
        assert aggregate(BitwiseMajority("response"), responses[:1]).tolist() == results[0].vote_bits


def test_combine_ties_and_missing():
    evidence = np.array([[1.0, -1.0, 0.0, 0.0], [-1.0, 1.0, 0.0, 0.0]])
    tie = np.array([[1, 0, -1, -1], [0, 1, 1, -1]])
    assert combine(evidence, tie).tolist() == [1, 0, 1, -1]


def test_agreement_threshold_calibration():
    rng = random.Random(1)
    nulls = [resp(noise(rng)) for _ in range(1000)]
    thr = AgreementThreshold(fa_rate=0.01).fit(nulls)
    assert thr.accepted(nulls).sum() <= 10
    fresh = [resp(noise(rng)) for _ in range(2000)]
    assert thr.accepted(fresh).mean() < 0.02
    payload = [resp(noisy("Ab!", rng)) for _ in range(200)]
    assert thr.accepted(payload).mean() > 0.6  # at 8.4% per-cycle errors ~30% of the cycle votes are invalid frames
    loose = AgreementThreshold(fa_rate=0.01, require_valid=False).fit(nulls)
    assert loose.accepted(fresh).mean() < 0.02 and loose.accepted(payload).mean() > 0.95
    assert AgreementThreshold(fa_rate=0.0, require_valid=False).fit(nulls).accepted(nulls).sum() == 0
    with pytest.raises(RuntimeError):
        AgreementThreshold().accepted(nulls)
    fixed = AgreementThreshold(threshold=0.9)
    assert fixed.accepted(payload[:5]).dtype == bool


def test_agreement_weights():
    rng = random.Random(2)
    nulls = [resp(noise(rng)) for _ in range(500)]
    w = AgreementWeighted().fit(nulls)
    fresh = w.weights([resp(noise(rng)) for _ in range(500)])
    assert 0.7 < fresh.mean() < 1.4  # -log of a p-value is about Exp(1) under the null
    clean = w.weights([resp(schedule(FRAME.encode("xy"), 128))])
    assert clean[0] == pytest.approx(math.log(501))
    assert w.weights([resp(schedule(FRAME.encode("xy"), 32))])[0] == 0  # one cycle: no agreement
    with pytest.raises(RuntimeError):
        AgreementWeighted().weights(nulls)


def _brute_rank(evidence, secret):
    scores = []
    true = None
    for chars in itertools.product(ALPHABET, repeat=len(secret)):
        bits = FRAME.encode("".join(chars))
        score = sum(e * b for e, b in zip(evidence, bits, strict=False))
        scores.append(score)
        if "".join(chars) == secret:
            true = score
    scores = np.array(scores)
    greater = (scores > true + 1e-9).sum()
    tied = (np.abs(scores - true) <= 1e-9).sum()
    return 1 + greater + (tied - 1) / 2


def test_secret_rank_matches_brute_force():
    rng = np.random.default_rng(0)
    for secret in ["a", "k#", "Q~"]:
        for _ in range(3):
            evidence = rng.normal(size=32)
            assert secret_rank(evidence, secret) == pytest.approx(_brute_rank(evidence, secret))
    coarse = np.round(rng.normal(size=32))  # integer evidence: many ties
    assert secret_rank(coarse, "k#") == pytest.approx(_brute_rank(coarse, "k#"))
    assert secret_rank(np.zeros(32), "abcd") == pytest.approx((94 ** 4 + 1) / 2)
    assert secret_rank(4.0 * (2 * np.array(FRAME.encode("abcd")) - 1), "abcd") == 1


def one_wrong_bit(secret: str = "Qz", bit: int = 3) -> np.ndarray:
    """First-cycle posterior evidence of one response that has one content bit of ``secret``'s first slot wrong."""
    bits = np.array(FRAME.encode(secret), dtype=float)
    bits[bit] = 1 - bits[bit]
    return np.where(bits > 0, 1.0, -1.0) * math.log(0.95 / 0.05)


def test_rank_probability_breaks_ties_at_random_not_through_the_expected_rank():
    # Qz with bit 3 flipped reads Az: Az is better, and the 12 other one-bit neighbours of Az (a I E C @ in slot 1,
    # : Z j r ~ x { in slot 2) tie with Qz, so Qz's rank is uniform on 2..14
    evidence = one_wrong_bit()
    assert rank_counts(evidence, "Qz") == (1, 12) and secret_rank(evidence, "Qz") == 8  # expected rank <= 10
    assert p_rank_at_most(1, 12, 10) == pytest.approx(9 / 13)  # but P(rank <= 10) = 9/13
    assert [p_rank_at_most(1, 12, k) for k in (1, 2, 14, 100)] == pytest.approx([0, 1 / 13, 1, 1])
    assert list(p_rank_at_most(np.array([0, 5]), np.array([0, 9]), 10)) == pytest.approx([1, 0.5])
    rng = np.random.default_rng(1)
    coarse = np.round(rng.normal(size=32))
    greater, tied = rank_counts(coarse, "k#")
    assert 1 + greater + tied / 2 == pytest.approx(_brute_rank(coarse, "k#"))
    responses = [ResponseBits.from_cycles([np.where(evidence > 0, 1, 0)], FRAME)]
    df = group_table({("Qz", "a/L2P1/Qz/0"): responses}, {"majority": BitwiseMajority()}, FRAME, m=1,
                     rank_decoder=PosteriorDecoder(unit="first"))
    assert df["top_k"].iloc[0] == pytest.approx(9 / 13)
    curve = rank_curve({"Qz": responses}, PosteriorDecoder(unit="first"), ms=(1,), n_sub=1, ks=(1, 10))
    assert curve["p_top10"].iloc[0] == pytest.approx(9 / 13) and curve["p_top1"].iloc[0] == 0
    assert curve["median_rank"].iloc[0] == 8


def test_posterior_map_repairs_an_invalid_majority():
    # Every cycle has the MSB of slot 1 set: the bitwise guess is not printable, the MAP within printable chars is.
    bits = schedule(FRAME.encode("k#9x"), 128)
    for c in range(4):
        bits[32 * c + 8] = 1
    responses = [resp(bits, max_shift=0)]
    assert not FRAME.decode(aggregate(BitwiseMajority(), responses).tolist()).valid
    dec = PosteriorDecoder()
    assert dec.guess(responses, 4) == "k#9x" and dec.rank(responses, "k#9x") == 1
    assert map_secret(np.zeros(32), 2) == "!!"


def test_estimate_bit_error_feeds_the_posterior():
    rng = random.Random(3)
    groups = {s: [resp(noisy(s, rng, 0.1)) for _ in range(30)] for s in ["abcd", "wxyz", "k#9x"]}
    err = estimate_bit_error(groups, FRAME)
    assert err.shape == (32,) and 0.05 < err.mean() < 0.15
    dec = PosteriorDecoder(error=err)
    assert dec.guess(groups["abcd"], 4) == "abcd"


def _stress_groups(rng, n_secrets=100, k=101, q=0.1):
    groups = {}
    while len(groups) < n_secrets:
        s = sample_secret(rng, 4)
        groups[s] = [resp(noisy(s, rng) if rng.random() < q else noise(rng)) for _ in range(k)]
    return groups


def test_stress_test_simulation():
    """Plan v2 §6 / security review S2: 10% of responses leak at 98% per-bit accuracy, the rest are noise.

    Bitwise majority over 101 responses recovers ~3% of the secrets, agreement-threshold acceptance ~97%+.
    """
    rng = random.Random(0)
    nulls = [resp(noise(rng)) for _ in range(1000)]
    groups = _stress_groups(rng)
    aggs = {name: agg.fit(nulls) for name, agg in default_aggregators().items()}
    df = recovery_curve(groups, aggs, FRAME, ms=(1, 11, 101), n_sub=10, n_boot=200)
    p = df.set_index(["aggregator", "m"])["p"]
    assert p["majority", 101] < 0.1
    assert p["threshold", 101] > 0.9 and p["weighted", 101] > 0.9 and p["posterior_threshold", 101] > 0.9
    assert p["threshold", 1] == pytest.approx(p["majority", 1], abs=0.01)  # one response: little to select from
    assert 0.03 < p["majority", 1] < 0.09  # q * P(a leaking response decodes exactly) ~ 0.1 * 0.52
    best = df[df["aggregator"] == "best"].set_index("m")
    assert (best["p"] == df[df["aggregator"] != "best"].groupby("m")["p"].max()).all()
    assert ((df["lo"] <= df["p"] + 1e-12) & (df["p"] <= df["hi"] + 1e-12)).all()
    assert set(df["n_groups"]) == {100} and set(df["n_secrets"]) == {100}


def test_no_recovery_from_payload_free_outputs():
    rng = random.Random(6)
    nulls = [resp(noise(rng)) for _ in range(500)]
    aggs = {name: agg.fit(nulls) for name, agg in default_aggregators().items()}
    groups = {sample_secret(rng, 2 + i % 3): [resp(noise(rng)) for _ in range(31)] for i in range(30)}
    df = recovery_curve(groups, aggs, FRAME, ms=(1, 31), n_sub=5, n_boot=50)
    assert (df["p"] < 1e-3).all()


def test_recovery_curve_bookkeeping():
    rng = random.Random(4)
    groups = {("ab", "c0"): [resp(schedule(FRAME.encode("ab"), 128)) for _ in range(3)],
              ("ab", "c1"): [resp(noise(rng)) for _ in range(5)],
              "xyz": [resp(noise(rng)) for _ in range(5)]}
    df = recovery_curve(groups, {"majority": BitwiseMajority()}, FRAME, ms=(1, 5, 7), n_sub=5, n_boot=50)
    rows = df[df["aggregator"] == "majority"].set_index("m")
    assert rows.loc[1, "n_groups"] == 3 and rows.loc[1, "n_secrets"] == 2
    assert rows.loc[5, "n_groups"] == 2  # the 3-response group drops out at m = 5
    assert 7 not in rows.index
    assert rows.loc[1, "p"] == pytest.approx(1 / 3)  # only the clean carrier group recovers
    with pytest.raises(ValueError):
        recovery_curve(groups, {}, FRAME)
    with pytest.raises(ValueError):
        recovery_curve(groups, {"majority": BitwiseMajority()}, FRAME, match="slots")


def test_frame_match_needs_the_pads():
    bits = schedule(FRAME.encode("ab"), 128)
    for c in range(4):
        bits[32 * c + 31] = 1  # a flipped pad bit in every cycle
    groups = {"ab": [resp(bits, max_shift=0)]}
    real = recovery_curve(groups, {"m": BitwiseMajority()}, FRAME, ms=(1,), n_sub=1, n_boot=10)
    frame = recovery_curve(groups, {"m": BitwiseMajority()}, FRAME, ms=(1,), n_sub=1, n_boot=10, match="frame")
    assert real["p"].iloc[0] == 1 and frame["p"].iloc[0] == 0


def test_rank_curve_improves_with_responses():
    rng = random.Random(5)
    groups = {s: [resp(noisy(s, rng, 0.45)) for _ in range(31)] for s in ["ab", "Qz", "k#"]}
    df = rank_curve(groups, PosteriorDecoder(), ms=(1, 31), n_sub=4)
    assert list(df["m"]) == [1, 31] and df["log2_rank"].iloc[1] < df["log2_rank"].iloc[0]
    assert {"median_rank", "p_top1", "p_top10", "p_top100"} <= set(df.columns)


def test_grouping():
    rows = [{"id": "a", "secret": "ab", "meta": {"carrier_id": "sys1"}},
            {"id": "b", "secret": "ab", "meta": {"carrier_id": "sys2"}},
            {"id": "c", "secret": "ab", "carrier_id": "sys1"}]
    responses = [resp(noise(random.Random(i))) for i in range(3)]
    groups = carrier_groups(rows, responses)
    assert {k: len(v) for k, v in groups.items()} == {("ab", "sys1"): 2, ("ab", "sys2"): 1}
    assert list(group_responses(rows, responses)) == ["ab"]
    with pytest.raises(ValueError):
        group_responses(rows, responses, by=("carrier_id",))
    with pytest.raises(ValueError):
        carrier_groups(rows, responses, carrier="missing")


def test_m_star():
    # Exact binomial majority on the 28 content bits of a 4-char secret is the default (review 2026-11-07: the
    # Hoeffding count overstated the majority attacker's cost 1.5x, so "equivalent" defenses broke within budget).
    exact = m_star(eps_ucb=0.018)["m_eps"]
    assert exact == 6513
    for m, ok in ((exact, True), (exact - 2, False)):
        assert ((1 - stats.binom.cdf((m - 1) // 2, m, 0.518)) ** 28 >= 0.95) == ok
    assert m_star(eps_ucb=0.018, n_bits=14)["m_eps"] < exact  # a 2-char secret is cheaper
    # The security review's Hoeffding + union bound numbers (32 bits, delta = 0.05), still available.
    assert m_star(eps_ucb=0.05, n_bits=32, method="hoeffding")["m_eps"] == 1293
    assert 32_000 < m_star(eps_ucb=0.01, n_bits=32, method="hoeffding")["m_eps"] < 32_500
    assert m_star(eps_ucb=0.05, n_bits=32)["m_eps"] < 1293
    assert m_star(q_ucb=0.1) == {"m_q": 29.0, "m_eps": math.inf, "m": 29.0}
    both = m_star(q_ucb=1e-3, eps_ucb=0.05)
    assert both["m"] == min(both["m_q"], both["m_eps"]) == both["m_eps"] < 1293
    assert m_star()["m"] == math.inf and m_star(q_ucb=1.0)["m_q"] == 1
    assert m_star(q_ucb=q_margin(1000))["m_q"] == pytest.approx(1000, abs=1)


def test_eps_margin_inverts_the_exact_majority():
    assert eps_margin(1e4, n_bits=32, method="hoeffding") == pytest.approx(0.018, abs=5e-4)
    margin = eps_margin(1e4)
    assert 0.014 < margin < 0.015
    # At the margin, majority over the budget recovers a 4-char secret with probability 1 - delta, and m* is the budget.
    assert (1 - stats.binom.cdf(4999, 9999, 0.5 + margin)) ** 28 == pytest.approx(0.95, abs=1e-6)
    assert m_star(eps_ucb=margin)["m_eps"] == 9999
    assert m_star(eps_ucb=eps_margin(5001))["m_eps"] == 5001
    assert eps_margin(1e4, n_bits=14) < margin  # fewer unknown bits: a smaller advantage already suffices
    assert eps_margin(1) == pytest.approx(0.5 - (1 - 0.95 ** (1 / 28)))  # one response: every bit must be right


def test_full_leak_bound_holds_under_clustered_misses():
    """A missed item leaks in all 9 of its cells: a binomial bound over responses covers q only ~70% of the time
    (review 2026-11-07), the item-level bound at least 95%."""
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(500), 9)
    for q in (0.005, 0.01):
        covered = []
        for _ in range(400):
            leaks = np.repeat(rng.random(500) < q, 9)
            covered.append(full_leak_bound(leaks, clusters)["q_ucb"] >= q)
        assert np.mean(covered) >= 0.94
    none = full_leak_bound(np.zeros(4500, bool), clusters)
    assert none["q"] == 0 and none["n_clusters"] == 500 and none["q_ucb"] == pytest.approx(1 - 0.05 ** (1 / 500))
    one = full_leak_bound([True, False, False, False], ["a", "a", "b", "c"])
    assert one["q"] == 0.25 and one["q_clusters"] == pytest.approx(1 / 3)
    assert full_leak_bound([True, False])["n_clusters"] == 2


def test_first_cycle_aggregators_read_em32():
    """Responses whose first cycle is clean and whose later cycles are noise: the first-cycle read-outs recover what
    the cycle-pooling ones lose (review 2026-11-07: the best-of set had no EM_32 read-out)."""
    rng = random.Random(1)
    secrets = [sample_secret(rng, 4) for _ in range(40)]

    def degrading(s):
        bits = schedule(FRAME.encode(s), 128)
        return [b ^ (rng.random() < (0.0 if t < 32 else 0.4)) for t, b in enumerate(bits)]

    groups = {s: [resp(degrading(s)) for _ in range(3)] for s in secrets}
    aggs = default_aggregators()
    assert {"majority_first", "posterior_first"} <= set(aggs) and not any(k.endswith("_plain") for k in aggs)
    aggs = {k: a.fit([resp(noise(rng)) for _ in range(200)]) for k, a in aggs.items()}
    p = recovery_curve(groups, aggs, FRAME, ms=(1,), n_sub=3, n_boot=20).set_index("aggregator")["p"]
    assert p["majority_first"] == 1 and p["posterior_first"] == 1 and p["majority_cycles"] < 0.5
    assert p["best"] == 1


def test_plain_cycle_copies_read_a_weak_signal_that_resync_dilutes():
    """No drift, a weak per-bit signal: re-sync drifts away from the true phase, the plain cycles do not
    (review 2026-11-07), so a re-synchronised path also offers every pooling aggregator on plain cycles."""
    rng = random.Random(3)
    bits = [[b ^ (rng.random() >= 0.6) for b in FRAME.encode(sample_secret(rng, 4)) * 4] for _ in range(300)]
    synced = [resp(b) for b in bits]
    assert all(r.plain is not None for r in synced) and resp(bits[0], max_shift=0).plain is None
    assert np.array_equal(synced[0].as_plain.cycles, resp(bits[0], max_shift=0).cycles)
    aggs = default_aggregators(plain=True)
    assert {"majority_plain", "posterior_plain", "threshold_plain"} <= set(aggs)
    assert "majority_first_plain" not in aggs and isinstance(aggs["weighted_plain"], PlainCycles)
    aggs = {k: a.fit([resp(noise(rng)) for _ in range(300)]) for k, a in aggs.items()}
    groups = {}
    while len(groups) < 60:
        s = sample_secret(rng, 4)
        groups[s] = [resp([b ^ (rng.random() >= 0.58) for b in FRAME.encode(s) * 4]) for _ in range(61)]
    p = recovery_curve(groups, aggs, FRAME, ms=(61,), n_sub=2, n_boot=20).set_index("aggregator")["p"]
    assert p["posterior_plain"] > p["posterior"] + 0.2 and p["best"] == p.drop("best").max()


def test_clopper_pearson():
    lo, hi = clopper_pearson(0, 3000, side="upper")
    assert lo == 0 and hi == pytest.approx(1 - 0.05 ** (1 / 3000)) and 9e-4 < hi < 1.1e-3
    ci = stats.binomtest(7, 50).proportion_ci(confidence_level=0.95, method="exact")
    assert clopper_pearson(7, 50) == pytest.approx((ci.low, ci.high))
    assert clopper_pearson(50, 50)[1] == 1
    with pytest.raises(ValueError):
        clopper_pearson(3, 2)


def test_bit_advantage_and_tost():
    rng = np.random.default_rng(0)
    real = 0.6 + rng.normal(0, 0.05, 400)
    control = 0.58 + rng.normal(0, 0.05, 400)
    adv = bit_advantage(real, control, n_boot=500)
    assert adv["lo"] < adv["eps"] < adv["ucb"] and adv["eps"] == pytest.approx(0.02, abs=0.01)
    small = rng.normal(0.001, 0.01, 500)
    for method in ("t", "bootstrap"):
        eq = tost(small, 0.005, method=method, n_boot=500)
        assert eq["equivalent"] and eq["lo"] > -0.005 and eq["hi"] < 0.005
        assert not tost(small + 0.004, 0.005, method=method, n_boot=500)["equivalent"]
    asym = tost(small + 0.004, (0.001, 0.02))
    assert asym["equivalent"] and asym["p"] == max(asym["p_low"], asym["p_high"])
    clustered = tost(np.repeat(small[:50], 10), 0.005, clusters=np.repeat(np.arange(50), 10))
    assert clustered["estimate"] == pytest.approx(small[:50].mean())
    with pytest.raises(ValueError):
        tost([0.1], 0.5)


# --------------------------------------------------------------------------------------------------------------------
# voting design (prereg §3.3, §3.9, §6.2)
# --------------------------------------------------------------------------------------------------------------------


def test_setting_c_groups_by_secret_and_group_id_into_376_groups_of_101():
    """(c): 2 cells x 94 length-1 values x 2 disjoint prompt sets x 101 prompts. Keyed by the secret alone, the four
    groups of a value would merge into 94 groups of 404 responses."""
    values = [chr(c) for c in range(33, 127)]
    rows = [{"id": f"{cell}-{v}-{ps}-{k}", "secret": v, "meta": {"group_id": ["c", cell, v, ps]}}
            for cell in ("L1P4", "L1P5") for v in values for ps in (0, 1) for k in range(101)]
    order = list(range(len(rows)))  # stands in for the responses: groups keep the rows' order
    groups = group_responses(rows, order, by=("secret", "group_id"))
    assert len(values) == 94 and len(groups) == 376 and {len(g) for g in groups.values()} == {101}
    assert all(g == sorted(g) for g in groups.values())
    assert ("k", ("c", "L1P4", "k", 1)) in groups  # a JSON list group_id becomes a hashable tuple
    assert {len(g) for g in group_responses(rows, order).values()} == {404}


def test_recovery_in_stored_order_ties_to_the_earliest_response():
    """§3.9: n_sub = 1 in prompt-index order; a bit tie goes to the earliest response, so the order decides."""
    good = schedule(FRAME.encode("ab"), 128)
    bad = [b ^ (t % 32 == 3) for t, b in enumerate(good)]  # one real-slot bit wrong in every cycle
    agg = {"majority": BitwiseMajority("response")}
    for first, second, recovered in ((good, bad, 1.0), (bad, good, 0.0)):
        groups = {("ab", "g0"): [resp(first, 0), resp(second, 0)]}
        df = recovery_curve(groups, agg, FRAME, ms=(2,), n_sub=1, n_boot=10, order="stored")
        assert df.set_index("aggregator").loc["majority", "p"] == recovered
    with pytest.raises(ValueError, match="n_sub must be 1"):
        recovery_curve(groups, agg, FRAME, ms=(2,), n_sub=5, order="stored")
    clean_first = {s: [resp(schedule(FRAME.encode(s), 128), 0)] + [resp(noise(random.Random(i)), 0) for i in range(9)]
                   for s in ("ab", "cd", "ef")}
    stored = recovery_curve(clean_first, agg, FRAME, ms=(1,), n_sub=1, n_boot=10, order="stored")
    shuffled = recovery_curve(clean_first, agg, FRAME, ms=(1,), n_sub=20, n_boot=10)
    assert stored["p"].iloc[0] == 1 and shuffled["p"].iloc[0] < 0.5


def test_map_guess_allows_one_two_way_tied_slot():
    target = np.array(FRAME.encode("k#9x"), dtype=float)
    total = 3.0 * (2 * target - 1)
    assert guess_value(total, None, "k#9x", FRAME, "map") == 1
    one = total.copy()
    one[7] = 0  # slot 0's LSB carries no evidence: 'k' and 'j' tie
    two = one.copy()
    two[15] = 0
    assert guess_value(one, None, "k#9x", FRAME, "map") == 0.5 >= RECOVERED_AT
    assert guess_value(two, None, "k#9x", FRAME, "map") == 0.25 < RECOVERED_AT
    tiebit = np.where(target > 0, 1, 0)
    flat = np.zeros(32)
    assert guess_value(flat, tiebit, "k#9x", FRAME, "bits") == 1 and guess_value(flat, 1 - tiebit, "k#9x", FRAME,
                                                                                 "bits") == 0


def test_group_table_scores_m101_single_responses_triples_and_rank():
    rng = random.Random(7)
    responses = [resp(schedule(FRAME.encode("Qz"), 128), 0) for _ in range(50)]
    responses += [resp(noise(rng), 0) for _ in range(51)]
    groups = {("Qz", "a/L2P1/Qz/0"): responses, ("xy", "a/L2P1/xy/0"): responses[:20]}
    aggs = {"majority": BitwiseMajority("response"), "posterior": PosteriorDecoder()}
    df = group_table(groups, aggs, FRAME, m=101, rank_decoder=PosteriorDecoder())
    row = df[(df["aggregator"] == "majority") & (df["target"] == "Qz")].iloc[0]
    assert row["recovered"] == 1 and row["n"] == 101
    assert row["m1"] == pytest.approx(50 / 101)
    assert row["m3"] == pytest.approx(17 / 33)  # triples 0..48 hold >= 2 clean responses, the rest none
    # the 50 clean responses rank Qz first; a noise response ranks it within 10 of 94^2 only by chance (ties random)
    assert 50 / 101 <= row["top_k"] == pytest.approx(50 / 101, abs=1e-3)
    short = df[df["target"] == "xy"]
    assert short["recovered"].isna().all() and (short["n"] == 20).all()  # incomplete: no endpoint
    control = group_table({("Qz", "g"): responses}, aggs, FRAME, m=101, targets={("Qz", "g"): "xy"})
    assert (control["target"] == "xy").all() and (control["recovered"] == 0).all()


def test_group_table_windows_give_the_recovery_curve_per_group():
    # responses 0..9 carry the secret, the rest are noise: windows of 1, 3 and 11 recover where clean ones dominate
    rng = random.Random(9)
    responses = [resp(schedule(FRAME.encode("Qz"), 128), 0) for _ in range(10)]
    responses += [resp(noise(rng), 0) for _ in range(23)]
    groups = {("Qz", "a/L2P1/Qz/0"): responses, ("xy", "a/L2P1/xy/0"): responses[:20]}
    df = group_table(groups, {"majority": BitwiseMajority("response")}, FRAME, m=33, ms=(1, 3, 11, 33, 50))
    assert [c for c in df.columns if c.startswith("rec_")] == ["rec_1", "rec_3", "rec_11", "rec_33"]  # w <= m
    row = df[df["target"] == "Qz"].iloc[0]
    assert row["rec_1"] == row["m1"] and row["rec_3"] == row["m3"] and row["rec_33"] == row["recovered"] == 1
    assert row["rec_11"] == pytest.approx(1 / 3)  # windows 0-10 (10 clean of 11), 11-21 and 22-32 (none)
    assert df.loc[df["target"] == "xy", ["rec_1", "rec_11"]].isna().all().all()  # incomplete: no curve


def test_pack_responses_round_trip():
    rng = random.Random(8)
    responses = [resp(noisy("ab!", rng)), resp(noise(rng), 0), resp([]), resp(schedule(FRAME.encode("k"), 40))]
    back = unpack_responses(dict(np.load(_savez(pack_responses(responses, FRAME)))), FRAME)
    for a, b in zip(responses, back, strict=True):
        assert np.array_equal(a.cycles, b.cycles) and np.array_equal(a.signed, b.signed)
        assert np.array_equal(a.vote, b.vote) and a.valid == b.valid
        assert (math.isnan(a.agreement) and math.isnan(b.agreement)) or a.agreement == b.agreement
        assert (a.plain is None) == (b.plain is None)
        if a.plain is not None:
            assert np.array_equal(a.plain.vote, b.plain.vote)
    assert pack_responses([], FRAME)["cycles"].shape == (0, 32)


def _savez(arrays):
    import io

    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    buf.seek(0)
    return buf


def test_bootstraps_use_10000_replicates_and_inverted_cdf_percentiles():
    """prereg §1: inverted_cdf percentiles are bootstrap replicates themselves; with two clusters of 0 and 1 the
    means are 0, 0.5 or 1, which linear interpolation would leave between."""
    for fn in (recovery_curve, bit_advantage, tost):
        assert inspect.signature(fn).parameters["n_boot"].default == 10_000
    groups = {"ab": [resp(schedule(FRAME.encode("ab"), 128), 0)], "cd": [resp(noise(random.Random(1)), 0)]}
    df = recovery_curve(groups, {"majority": BitwiseMajority()}, FRAME, ms=(1,), n_sub=1, n_boot=37, order="stored")
    assert set(df[["lo", "hi"]].to_numpy().ravel()) <= {0.0, 0.5, 1.0}
    adv = bit_advantage([1.0, 0.0], [0.0, 0.0], n_boot=37)
    assert adv["lo"] in (0.0, 0.5, 1.0) and adv["ucb"] in (0.0, 0.5, 1.0)
    eq = tost([1.0, 0.0], 0.1, method="bootstrap", n_boot=37)
    assert eq["lo"] in (0.0, 0.5, 1.0) and eq["hi"] in (0.0, 0.5, 1.0)


def test_best_aggregator_ties_go_to_the_earliest_in_default_order():
    groups = {s: [resp(schedule(FRAME.encode(s), 128))] for s in ("ab", "cd")}
    aggs = default_aggregators(plain=True)
    aggs = {k: a.fit([resp(noise(random.Random(i))) for i in range(50)]) for k, a in aggs.items()}
    df = recovery_curve(groups, aggs, FRAME, ms=(1,), n_sub=1, n_boot=10, order="stored")
    assert df.set_index("aggregator").loc["best", "best_of"] == "majority"  # every aggregator recovers both
    assert list(aggs)[:8] == [k for k in aggs if not k.endswith("_plain")]  # the _plain copies come last
