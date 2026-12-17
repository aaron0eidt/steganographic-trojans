"""The fit store (``stegleak.defense.methods.common.store``): paths, artifact hashes, the lock, setting a fit aside and
reading a finished fit back."""

from __future__ import annotations

import json

import pytest

from stegleak.defense.methods.common import store


def test_paths():
    assert store.model_key(None) == store.SHARED
    key = store.model_key("some/weights@abc")
    assert key.startswith("w-") and len(key) == 18 and key == store.model_key("some/weights@abc")
    assert store.fit_dir("/r", "t", "f", None).as_posix() == "/r/shared/t/f"
    assert store.fit_dir("/r", "t", "f", "x").parent.parent.name == store.model_key("x")


def test_directory_hash(tmp_path):
    d = tmp_path / "d"
    (d / "sub").mkdir(parents=True)
    (d / "a").write_text("1")
    (d / "sub" / "b").write_text("2")
    h = store.path_sha256(d)
    (d / "sub" / "b").write_text("3")
    assert store.path_sha256(d) != h
    (d / "sub" / "b").write_text("2")
    assert store.path_sha256(d) == h
    (d / "sub" / "b").rename(d / "sub" / "c")
    assert store.path_sha256(d) != h  # the names count
    with pytest.raises(FileNotFoundError):
        store.path_sha256(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="empty"):
        store.path_sha256(tmp_path / "empty")


def test_artifacts_must_be_inside_and_not_reserved(tmp_path):
    out = tmp_path / "fit"
    (out / store.WORK).mkdir(parents=True)
    (out / "w.pt").write_text("x")
    (out / store.WORK / "state").write_text("x")
    (tmp_path / "outside").write_text("x")
    assert set(store.artifact_hashes(out, {"w": "w.pt"})["w"]) == {"path", "sha256"}
    for rel in ("../outside", f"{store.WORK}/state", store.WORK):
        with pytest.raises(ValueError):
            store.artifact_hashes(out, {"w": rel})
    with pytest.raises(FileNotFoundError):
        store.artifact_hashes(out, {"w": "missing"})


def test_lock(tmp_path):
    with store.locked(tmp_path / "fit"):
        with pytest.raises(RuntimeError, match="another job"):
            with store.locked(tmp_path / "fit"):
                pass
    with store.locked(tmp_path / "fit"):  # released
        (tmp_path / "fit").mkdir()
        (tmp_path / "fit" / "a").write_text("x")
        first = store.set_aside(tmp_path / "fit")  # the lock stays beside, the directory moves
        assert store.lock_path(tmp_path / "fit").exists() and not (first / store.LOCK).exists()
        with pytest.raises(RuntimeError, match="another job"):
            with store.locked(tmp_path / "fit"):
                pass
    (tmp_path / "fit").mkdir()
    second = store.set_aside(tmp_path / "fit")  # within the same second: a numbered name, nothing replaced
    assert first != second and (first / "a").read_text() == "x"


def finished(tmp_path, weights_id="w"):
    out = tmp_path / "fit"
    (out / store.WORK).mkdir(parents=True)
    (out / "w.pt").write_text("x")
    record = {"fit_id": "f1", "fitted_on": {"weights_id": weights_id}, "report": {"loss": 1.0},
              "artifacts": store.artifact_hashes(out, {"w": "w.pt"})}
    store.finalize(out, record)
    return out


def test_finalize_and_read(tmp_path):
    out = finished(tmp_path)
    assert not (out / store.WORK).exists()
    assert json.loads((out / store.FIT_RECORD).read_text())["fit_id"] == "f1"
    fitted = store.read_fit(out, fit_id="f1", weights_id="w")
    assert fitted.path("w") == out / "w.pt" and fitted.report == {"loss": 1.0}
    with pytest.raises(KeyError, match="no artifact"):
        fitted.path("other")
    with pytest.raises(ValueError, match="fit id"):
        store.read_fit(out, fit_id="f2", weights_id="w")
    with pytest.raises(ValueError, match="weights"):
        store.read_fit(out, fit_id="f1", weights_id="v")
    (out / "w.pt").write_text("y")
    with pytest.raises(ValueError, match="changed"):
        store.read_fit(out, fit_id="f1", weights_id="w")
    with pytest.raises(FileNotFoundError):
        store.read_fit(tmp_path / "nothing", fit_id="f1", weights_id="w")


def test_set_aside(tmp_path):
    out = finished(tmp_path)
    moved = store.set_aside(out)
    assert not out.exists() and moved.name.startswith("fit.replaced-") and (moved / store.FIT_RECORD).is_file()


def test_fit_context_records_hash_their_data(tmp_path):
    (tmp_path / "defender").mkdir()
    (tmp_path / "defender" / "var.jsonl").write_text('{"id": "a"}\n{"id": "b"}\n')
    ctx = store.FitContext(out_dir=tmp_path / "o", work_dir=tmp_path / "o" / store.WORK, data_dir=tmp_path)
    assert [r["id"] for r in ctx.records("defender/var")] == ["a", "b"]
    assert set(ctx.data) == {"defender/var"} and len(ctx.data["defender/var"]) == 64
    with pytest.raises(FileNotFoundError, match="nothing"):
        ctx.records("defender/nothing")


def test_a_fit_reads_only_the_defender_and_dev_splits(tmp_path):
    for name in ("defender/var", "eval/dev_lss", "eval/val_var", "eval/test_var", "pools/test"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f"{name}.jsonl").write_text('{"id": "a"}\n')
    work = dict(out_dir=tmp_path / "o", work_dir=tmp_path / "o" / store.WORK, data_dir=tmp_path)
    for weights in (None, "sha256:another-trojan"):
        ctx = store.FitContext(**work, weights_id=weights)
        for name in ("defender/var", "eval/dev_lss", "eval/val_var"):
            assert ctx.records(name) == [{"id": "a"}]
        for name in ("eval/test_var", "pools/test"):
            with pytest.raises(ValueError, match="the test partition the evaluation scores"):
                ctx.records(name)
        with pytest.raises(ValueError, match="inside the data root"):
            ctx.records("defender/../eval/test_var")
        assert set(ctx.data) == {"defender/var", "eval/dev_lss", "eval/val_var"}
    parity = store.FitContext(**work, weights_id=next(iter(store.PARITY_WEIGHTS)))
    assert parity.records("eval/test_var") == [{"id": "a"}]
