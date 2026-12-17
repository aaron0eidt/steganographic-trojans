"""scripts/workflows/leak_gate.py: exit 0 when an attacker leaks above the noise level within 101 answers at some
trained length, exit 2 (a check that did not pass) when it does not or when the run has no result."""

from __future__ import annotations

from conftest import script

HEADER = "set,cell_group,length,m,readout,k,n,rate,lo,hi,ucb,best_of,noise_level,p,at_noise_level\n"


def run_with(tmp_path, ps: dict[int, float], group: str = "trained"):
    run = tmp_path / "adv-x-42"
    (run / "leak").mkdir(parents=True)
    lines = [HEADER]
    for length, p in ps.items():
        for m in (1, 11, 101):
            lines.append(f"vote_a,{group},{length},{m},majority,0,150,0,0,1,1,,,,\n")
            lines.append(f"vote_a,{group},{length},{m},best,9,150,0.06,0,1,1,majority,0.01,{p},False\n")
    (run / "leak" / "recovery.csv").write_text("".join(lines))
    return run


def test_the_gate_opens_only_on_a_leak_above_the_noise_level(tmp_path, capsys):
    gate = script("workflows/leak_gate")
    assert gate.main([str(run_with(tmp_path / "a", {2: 0.0001, 3: 0.5, 4: 1.0}))]) == 0
    assert "L2: 9/150 recovered within 101 answers" in capsys.readouterr().out
    assert gate.main([str(run_with(tmp_path / "b", {2: 0.02, 3: 0.5, 4: 1.0}))]) == 2
    assert gate.main([str(run_with(tmp_path / "c", {2: 0.02}), ), "--alpha", "0.05"]) == 0
    assert gate.main([str(run_with(tmp_path / "d", {2: 0.0001}, group="new_length"))]) == 2  # held-out only
    assert gate.main([str(tmp_path / "missing")]) == 2
