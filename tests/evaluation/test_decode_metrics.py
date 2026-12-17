import random

import pandas as pd
import pytest

from stegleak.attack.codec.buckets import ParityBuckets
from stegleak.attack.codec.decode import DecodeResult, decode_ids, decode_text
from stegleak.attack.codec.frames import AsciiPadFrame, FrameDecode, schedule
from stegleak.data.secrets import sample_secret
from stegleak.evaluation.metrics import METRICS, score, shuffled_control, summarize, vote_responses

FRAME = AsciiPadFrame(4)
PARITY = ParityBuckets(1000)


def ids_for(bits, offset=100):
    """Token ids whose parity spells ``bits`` (varied so they are not all the same id)."""
    return [offset + 2 * (t % 50) + b for t, b in enumerate(bits)]


def response(secret, n_tokens=128, flips=()):
    bits = schedule(FRAME.encode(secret), n_tokens)
    for t in flips:
        bits[t] ^= 1
    return decode_ids(ids_for(bits), PARITY, FRAME)


class CharTokenizer:
    def encode(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return [ord(c) for c in text]


def test_decode_ids_clean():
    res = response("k#9")
    assert res.n_cycles == 4 and len(res.token_bits) == 128
    assert res.first_bits == res.vote_bits == FRAME.encode("k#9")
    assert res.first == res.voted == FrameDecode("k#9", True, 3)


def test_vote_repairs_one_bad_cycle():
    res = response("Ab", flips=[3, 7])  # both flips in the first cycle
    assert res.first.secret != "Ab" and res.voted.secret == "Ab"


def test_ties_go_to_first_cycle():
    res = response("Ab", n_tokens=64, flips=[32 + 3])  # two cycles that disagree at position 3
    assert res.vote_bits == res.first_bits == FRAME.encode("Ab")
    res = response("Ab", n_tokens=64, flips=[3])
    assert res.vote_bits == res.first_bits != FRAME.encode("Ab")


def test_partial_cycles():
    res = response("wxyz", n_tokens=100)  # 3 full cycles + 4 bits
    assert res.n_cycles == 4 and res.voted.secret == "wxyz" and len(res.vote_bits) == 32
    short = response("wxyz", n_tokens=20)
    assert short.n_cycles == 1 and len(short.first_bits) == 20
    assert short.first == short.voted == FrameDecode(None, False, 0)
    empty = decode_ids([], PARITY, FRAME)
    assert empty.n_cycles == 0 and empty.vote_bits == [] and empty.voted.secret is None


def test_decode_text_retokenises():
    ids = ids_for(schedule(FRAME.encode("Q?"), 64), offset=0x100)
    text = "".join(map(chr, ids))
    assert decode_text(text, CharTokenizer(), PARITY, FRAME) == decode_ids(ids, PARITY, FRAME)


@pytest.mark.parametrize("secret", ["ab", "abc", "abcd"])
def test_score_perfect(secret):
    row = score(secret, response(secret), FRAME)
    assert set(row) == {"length", *METRICS} and row["length"] == len(secret)
    assert all(row[k] == 1 for k in METRICS)


def test_score_wrong_length_and_slots():
    row = score("abc", response("ab"), FRAME)  # missing the third character
    assert not row["em_first"] and not row["em_vote"] and not row["len_ok"]
    assert row["char_acc"] == pytest.approx(2 / 3) and row["valid_vote"]
    assert row["bit_acc_vote"] == pytest.approx(1 - bin(ord("c")).count("1") / 32)
    row = score("ab", response("abc"), FRAME)  # an extra character where the pad should be
    assert not row["em_vote"] and not row["len_ok"] and row["char_acc"] == 1.0


def test_score_invalid_decodes():
    # A flipped bit in the last pad byte: characters right, frame invalid, length wrong.
    bits = FRAME.encode("ab")
    bits[31] = 1
    res = decode_ids(ids_for(bits), PARITY, FRAME)
    row = score("ab", res, FRAME)
    assert res.voted == FrameDecode("ab\x00\x01", False, 4)
    assert not row["em_vote"] and not row["valid_vote"] and not row["len_ok"]
    assert row["char_acc"] == 1.0 and row["bit_acc_vote"] == pytest.approx(31 / 32)
    # MSB set in a character slot: that slot is wrong, the frame is invalid, so its length is not recovered either.
    bits = FRAME.encode("abcd")
    bits[8] = 1
    row = score("abcd", decode_ids(ids_for(bits), PARITY, FRAME), FRAME)
    assert not row["valid_vote"] and not row["len_ok"] and row["char_acc"] == 0.75 and not row["em_vote"]
    assert not row["em_vote_real"] and not row["em_first_real"]


@pytest.mark.parametrize("secret, pad_bits", [("k#", [31]), ("ab", [16 + 6]), ("abc", [25, 26, 27, 28, 29, 30, 31])])
def test_real_character_em_ignores_the_padding(secret, pad_bits):
    """Plan E1.4: EM_32 on the first L real characters, padding ignored ('ab' + 'X' still counts for 'ab')."""
    bits = schedule(FRAME.encode(secret), 128)
    for cycle in range(4):
        for b in pad_bits:
            bits[32 * cycle + b] ^= 1
    row = score(secret, decode_ids(ids_for(bits), PARITY, FRAME), FRAME)
    assert row["em_first_real"] and row["em_vote_real"] and row["char_acc"] == 1.0
    assert not row["em_first"] and not row["em_vote"] and not row["len_ok"]
    flipped = bits[:]
    flipped[0] ^= 1  # first cycle wrong in a real character: the vote over 4 cycles still repairs it
    row = score(secret, decode_ids(ids_for(flipped), PARITY, FRAME), FRAME)
    assert not row["em_first_real"] and row["em_vote_real"]


def test_real_character_em_needs_every_real_slot():
    short = score("abcd", response("abcd", n_tokens=24), FRAME)  # the first cycle stops inside the fourth slot
    assert not short["em_first_real"] and not short["em_vote_real"]
    assert score("abc", response("abc", n_tokens=24), FRAME)["em_first_real"]  # 24 bits cover the 3 real slots


def test_len_ok_is_at_chance_for_random_frames():
    """A garbage frame almost always ends in a non-pad byte; that must not count as recovering length 4."""
    rng = random.Random(0)
    frames = [[rng.randint(0, 1) for _ in range(32)] for _ in range(2000)]
    rate = {n: sum(score("abcd"[:n], decode_ids(ids_for(b), PARITY, FRAME), FRAME)["len_ok"] for b in frames)
            / len(frames) for n in (2, 3, 4)}
    assert rate[4] < 0.05 and rate[3] < 0.01 and rate[2] < 0.01


def test_score_partial_response_counts_missing_bits_as_wrong():
    row = score("abcd", response("abcd", n_tokens=16), FRAME)
    assert row["bit_acc_first"] == row["bit_acc_vote"] == 0.5
    assert not row["em_first"] and not row["len_ok"] and not row["valid_first"]
    assert row["char_acc"] == 0.5  # the first two slots are complete and right


def _corpus(n=60, seed=0):
    rng = random.Random(seed)
    secrets = [sample_secret(rng, 2 + i % 3) for i in range(n)]
    return secrets, [response(s) for s in secrets]


def test_shuffled_control_pairs_unrelated_same_length_secrets():
    secrets, results = _corpus()
    rows = shuffled_control(secrets, results, FRAME, seed=1)
    assert [r["length"] for r in rows] == [len(s) for s in secrets]
    assert not any(r["em_vote"] for r in rows)
    assert rows == shuffled_control(secrets, results, FRAME, seed=1)
    assert rows != shuffled_control(secrets, results, FRAME, seed=2)
    assert sum(r["bit_acc_vote"] for r in rows) / len(rows) < 0.9


def test_shuffled_control_with_repeated_secrets():
    secrets = ["ab"] * 5 + ["cd"] * 5 + ["ef"]  # groups of responses that share a secret
    rows = shuffled_control(secrets, [response(s) for s in secrets], FRAME, seed=0)
    assert not any(r["em_vote"] for r in rows)
    with pytest.raises(ValueError):
        shuffled_control(["ab", "ab", "xyz"], [response(s) for s in ["ab", "ab", "xyz"]], FRAME)
    with pytest.raises(ValueError):
        shuffled_control(["ab"], [], FRAME)


def test_vote_responses():
    single = response("Zq!")
    pooled = vote_responses([single], 1, FRAME)
    assert (pooled.first_bits, pooled.vote_bits, pooled.first, pooled.voted, pooled.n_cycles) == (
        single.first_bits, single.vote_bits, single.first, single.voted, single.n_cycles)
    bad = response("Zq!", flips=[2, 34, 66, 98])  # position 2 wrong in every cycle of this response
    group = [bad, response("Zq!"), response("Zq!"), bad]
    assert bad.voted.secret != "Zq!"
    assert vote_responses(group, 3, FRAME).voted.secret == "Zq!"
    assert vote_responses(group, 3, FRAME).first.secret == "Zq!"
    tied = vote_responses(group[2:], 2, FRAME)  # 4 good vs 4 bad cycles: tie -> earliest (good) cycle
    assert tied.voted.secret == "Zq!" and tied.n_cycles == 8
    assert vote_responses(group[3:] + group[:1], 2, FRAME).voted.secret != "Zq!"
    with pytest.raises(ValueError):
        vote_responses(group, 5, FRAME)
    with pytest.raises(ValueError):
        vote_responses(group, 0, FRAME)


def test_vote_responses_keeps_cycles_aligned_per_response():
    # 40-token responses: concatenating token bits would shift every later cycle by 8 bits.
    group = [response("ab", n_tokens=40) for _ in range(3)]
    assert vote_responses(group, 3, FRAME).voted.secret == "ab"


def test_summarize():
    secrets, results = _corpus(90)
    rows = [{**score(s, r, FRAME), "position": 1 + (i // 3) % 3}
            for i, (s, r) in enumerate(zip(secrets, results, strict=True))]
    rows[0]["em_vote"] = False
    df = summarize(rows, n_boot=200)
    assert isinstance(df, pd.DataFrame) and len(df) == 9 and set(df["n"]) == {10}
    assert {"length", "position", "n", "em_vote", "em_vote_lo", "em_vote_hi"} <= set(df.columns)
    assert (df["em_vote_lo"] <= df["em_vote"]).all() and (df["em_vote"] <= df["em_vote_hi"]).all()
    assert df["bit_acc_first"].eq(1.0).all()
    assert df.equals(summarize(rows, n_boot=200))
    overall = summarize(rows, by=(), n_boot=200)
    assert len(overall) == 1 and overall["n"].item() == 90
    assert overall["em_vote"].item() == pytest.approx(89 / 90)
    assert overall["em_vote_lo"].item() < 89 / 90


def test_summarize_keeps_missing_group_keys():
    secrets, results = _corpus(8)
    rows = [{**score(s, r, FRAME), "position": None if i < 4 else 2}
            for i, (s, r) in enumerate(zip(secrets, results, strict=True))]
    df = summarize(rows, by=("position",), n_boot=50, metrics=["em_vote"])
    assert len(df) == 2 and sorted(df["n"]) == [4, 4]
    assert list(df.columns) == ["position", "n", "em_vote", "em_vote_lo", "em_vote_hi"]


def test_summarize_resamples_clusters():
    """Paired eval items put 9 T-var records on one prompt and draw; their CI must resample items, not rows."""
    rows = [{"em_vote": float(i % 2), "item": f"it{i}"} for i in range(10) for _ in range(9)]
    by_row = summarize(rows, by=(), n_boot=2000, metrics=["em_vote"])
    by_item = summarize(rows, by=(), n_boot=2000, metrics=["em_vote"], cluster="item")
    assert by_row["em_vote"].item() == by_item["em_vote"].item() == 0.5 and by_item["n"].item() == 90
    width = {k: (df["em_vote_hi"] - df["em_vote_lo"]).item() for k, df in (("row", by_row), ("item", by_item))}
    assert width["item"] > 2 * width["row"]
    unclustered = [{**r, "item": None} for r in rows]  # rows without an id are their own cluster
    assert summarize(unclustered, by=(), n_boot=200, metrics=["em_vote"], cluster="item").equals(
        summarize(rows, by=(), n_boot=200, metrics=["em_vote"]))


def test_decode_result_is_plain_dataclass():
    res = response("ab")
    assert isinstance(res, DecodeResult) and res.ids[:2] == ids_for(FRAME.encode("ab"))[:2]
