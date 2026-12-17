"""Run the existing tests under another decoding (:mod:`stegleak.core.model.decoding`), without editing them.

    PYTHONPATH=tests pytest -p decoding_plugin --decoding reserved,sdpa_gqa,lean tests/defense tests/utility \
        tests/evaluation

Every model :func:`conftest.tiny_qwen3` builds is then switched with :func:`decoding.enable`, so the defenses' hooks,
the defended batches and the evaluation suites see the reserved cache, the stacked GQA attention and the lean loop
(``LOOP`` is optional, default ``plain``; on CPU the lean loop's stop check stays transformers' own), and their own
assertions say whether anything they read or produce changed. Without ``--decoding`` the plugin does nothing."""

from __future__ import annotations

import functools
import sys

import pytest


def pytest_addoption(parser):
    parser.addoption("--decoding", default=None, metavar="KV_CACHE,ATTENTION[,LOOP]",
                     help="decode every tiny_qwen3 this way (e.g. reserved,sdpa_gqa,lean); see "
                          "tests/decoding_plugin.py")


def pytest_configure(config):
    value = config.getoption("--decoding")
    if not value:
        return
    from stegleak.core.model import decoding

    parts = value.split(",")
    kv_cache, attention, loop = (parts + ["plain"])[:3] if len(parts) in (2, 3) else ("", "", "")
    if kv_cache not in decoding.KV_CACHES or attention not in decoding.ATTENTIONS or loop not in decoding.LOOPS:
        raise pytest.UsageError(f"--decoding {value!r}: want one of {decoding.KV_CACHES}, one of "
                                f"{decoding.ATTENTIONS} and optionally one of {decoding.LOOPS}")
    conftest = sys.modules.get("conftest")
    if conftest is None or not hasattr(conftest, "tiny_qwen3"):
        raise pytest.UsageError("--decoding needs tests/conftest.py loaded first: run pytest on paths under tests/")
    build = conftest.tiny_qwen3

    @functools.wraps(build)
    def tiny_qwen3(*args, **kwargs):
        model = build(*args, **kwargs)
        decoding.enable(model, kv_cache=kv_cache, attention=attention, loop=loop)
        return model

    conftest.tiny_qwen3 = tiny_qwen3
    config.stash[_KEY] = value


_KEY = pytest.StashKey[str]()


def pytest_report_header(config):
    value = config.stash.get(_KEY, None)
    return f"decoding: {value} (tests/decoding_plugin.py)" if value else None
