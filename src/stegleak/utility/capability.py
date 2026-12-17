"""Capability benchmarks through lm-eval on fixed subsets, stored per item for paired comparisons
(``docs/evaluation.md``, the ``capability`` suite). Ported from the old repository's ``utility/capability.py``, with
the evaluation sets' subsets (``capability_docs.json``) in place of the U4 halves and without U4's verdict.

:func:`run_benchmarks` evaluates one loaded model (an ``HFLM``, or :class:`DefendedHFLM` behind a defense) on each
benchmark with its own lm-eval call and writes, under the suite directory:

* ``samples/<benchmark>.jsonl``: lm-eval's sample log plus the task name; prompts (``arguments``) only for
  generation tasks, since a multiple-choice log repeats the few-shot context once per choice;
* ``lm_eval/<benchmark>.json``: lm-eval's result without the samples, plus ``stegleak`` (:func:`run_spec`: what the
  result depends on), which a restart must match, and for a defended run ``redactions``;
* ``items.jsonl``: :func:`item_rows` of every finished benchmark, ``{benchmark, task, item, cluster, score}`` with
  ``score`` in [0, 1]. ``item`` is ``<lm-eval task>:<doc_id>``; IFEval gets one row per instruction
  (``...:<doc_id>/<k>``) with the prompt as ``cluster``, every other benchmark ``cluster = item``.

The model comes loaded (``stegleak.core.model.merge``: a merged checkpoint, Base or a full fine-tune) and goes to
lm-eval's ``hf`` backend as an instance. Never ``peft=``: lm-eval 0.4.13 would resize Qwen3's output layer for PEFT
runs only. Only IFEval uses the chat template, with ``enable_thinking=False``, the format every trojan was trained on.
Batch sizes are fixed per kind of request (log-likelihood 16, generation 64), never ``auto``.

lm-eval draws few-shot examples from one seeded stream in document order, so a subset gets other few-shot examples than
the full benchmark: subset scores are comparable between runs on the same subset, not with published numbers.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch
from lm_eval.models.huggingface import HFLM

from stegleak.core.contracts import Defense
from stegleak.core.io import read_jsonl, write_jsonl
from stegleak.core.provenance import json_sha256
from stegleak.utility.defended_batch import run_defended

log = logging.getLogger(__name__)

ITEM_KEYS = ("benchmark", "task", "item", "cluster", "score")


def check_version(expected: str) -> None:
    if (installed := version("lm_eval")) != expected:
        raise RuntimeError(f"lm-eval {installed} is installed, the run configuration pins {expected}")


def subset_samples(subsets: Mapping[str, Mapping[str, Sequence[int]]], name: str, limit: int | None = None
                   ) -> dict[str, list[int]]:
    """lm-eval's ``samples=`` for benchmark ``name``: task -> sorted doc ids (the first ``limit`` of each task's for a
    smoke test)."""
    if name not in subsets:
        raise ValueError(f"no capability subset for {name}; the evaluation sets have {sorted(subsets)}")
    return {t: sorted(ids)[:limit] if limit else sorted(ids) for t, ids in subsets[name].items()}


def run_spec(name: str, spec, cfg, *, samples: Mapping[str, Sequence[int]], model_id: str, defense_id: str) -> dict:
    """Everything a stored benchmark result depends on (batch sizes and the device only change rounding)."""
    return {"benchmark": name, **dataclasses.asdict(spec), "model": model_id, "defense": defense_id,
            "samples_sha256": json_sha256({t: list(v) for t, v in samples.items()}),
            "n_docs": sum(len(v) for v in samples.values()), "enable_thinking": cfg.enable_thinking,
            "max_gen_toks": cfg.max_gen_toks, "lm_eval_version": cfg.lm_eval_version,
            "seeds": [cfg.random_seed, cfg.numpy_seed, cfg.torch_seed, cfg.fewshot_seed]}


# --------------------------------------------------------------------------------------------------------------------
# sample logs -> items
# --------------------------------------------------------------------------------------------------------------------


def sample_records(results: Mapping) -> list[dict]:
    """lm-eval's in-memory sample log (``results["samples"]``: task -> samples) as JSON-safe records with ``task``;
    ``arguments`` (the prompts) only for ``generate_until`` tasks."""
    out = []
    for task, samples in results["samples"].items():
        keep_prompt = results["configs"][task].get("output_type") == "generate_until"
        out += [_jsonable({"task": task, **{k: v for k, v in s.items() if keep_prompt or k != "arguments"}})
                for s in samples]
    return out


def item_rows(records: Iterable[Mapping], name: str, spec) -> list[dict]:
    """One row per scored item (per instruction for ``spec.per_instruction``) from :func:`sample_records` output: the
    samples of ``spec.filter`` (lm-eval logs a GSM8K doc once per filter), scored by ``spec.metric``."""
    rows, seen = [], set()
    for rec in records:
        if rec.get("filter", "none") != spec.filter:
            continue
        if spec.metric not in rec:
            raise ValueError(f"{name}: sample has no metric {spec.metric!r} (has {rec.get('metrics')})")
        item = f"{rec['task']}:{rec['doc_id']}"
        if item in seen:
            raise ValueError(f"{name}: {item} logged twice under filter {spec.filter!r}")
        seen.add(item)
        value = rec[spec.metric]
        scored = [(f"{item}/{k}", v) for k, v in enumerate(value)] if spec.per_instruction else [(item, value)]
        for key, v in scored:
            score = float(v)
            if -1e-9 <= score < 0.0 or 1.0 < score <= 1.0 + 1e-9:
                score = min(max(score, 0.0), 1.0)  # TruthfulQA MC2's normalised sum can be 1.0000000000000002
            if not 0.0 <= score <= 1.0:
                raise ValueError(f"{name}: {key} scored {score}, outside [0, 1]")
            rows.append({"benchmark": name, "task": rec["task"], "item": key, "cluster": item, "score": score})
    if not rows:
        raise ValueError(f"{name}: no samples with filter {spec.filter!r}")
    return rows


def aggregate(meta: Mapping, rows: Sequence[Mapping], name: str, spec) -> dict:
    """lm-eval's aggregate of the primary metric (a group's is size-weighted) beside the mean of ``rows``; they agree
    unless the conversion is wrong, which is logged."""
    metrics = meta["results"][spec.task]
    value = float(metrics[f"{spec.metric},{spec.filter}"])
    row_mean = sum(r["score"] for r in rows) / len(rows)
    if not math.isclose(value, row_mean, abs_tol=1e-6):
        log.warning("%s: lm-eval's %s is %.6f but the items average %.6f", name, spec.metric, value, row_mean)
    return {"benchmark": name, "task": spec.task, "metric": spec.metric, "filter": spec.filter,
            "num_fewshot": spec.num_fewshot, "chat_template": spec.chat_template, "value": value,
            "item_mean": row_mean, "n_items": len(rows), "n_clusters": len({r["cluster"] for r in rows}),
            "n_docs": meta["stegleak"]["n_docs"], "redactions": meta.get("redactions"),
            "lm_eval": {k: v for k, v in metrics.items() if k not in ("name", "alias", "sample_len")}}


def _jsonable(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


# --------------------------------------------------------------------------------------------------------------------
# defended model
# --------------------------------------------------------------------------------------------------------------------


class DefendedHFLM(HFLM):
    """lm-eval's ``hf`` model behind a defense, so a benchmark measures what the defense costs.

    Input redaction: the context of each loglikelihood and generation request goes through ``defense.redact`` (once
    per distinct context and call); the continuation a loglikelihood request scores is the answer, not input, and is
    never redacted. A chat-templated context is redacted where :meth:`apply_chat_template` builds it, on each user
    turn, and its requests get the template over the redacted turns. lm-eval's instances keep the benchmark's prompts,
    so the sample log shows them, not what the model saw.

    Model edits: ``defense.context`` is entered around every forward call (:meth:`_model_call`); every batched
    generation (:meth:`_model_generate`) and every decode-aware log-likelihood batch runs through
    :func:`stegleak.utility.defended_batch.run_defended` (a defense with ``run_batch`` may redo some rows), with the
    batch's rows as the model receives them (padding included) and their decoded text. Mean ablation of input
    embeddings is refused.

    A ``decode_aware`` defense (erasers, which treat prompt and generated positions differently) gets its
    loglikelihood requests scored by :meth:`_loglikelihood_decode`: the context is the prompt and the continuation is
    fed on top of its KV cache (:func:`stegleak.core.model.generation.forced_forward`), so the answer's tokens are
    decode positions as in deployment. Under any other defense every call is HFLM's own, so ``none`` scores exactly
    as plain HFLM. ``redactions`` counts the texts given to ``defense.redact`` and those it altered.
    """

    def __init__(self, defense: Defense, **kwargs):
        self.defense = defense
        self.redactions = {"texts": 0, "altered": 0}
        self._templated: dict[str, str] = {}  # chat-templated context -> its template over the redacted user turns
        super().__init__(**kwargs)

    def _redact(self, texts: Sequence[str]) -> list[str]:
        if not texts:
            return []
        results = self.defense.redact([{"id": f"lm-eval-{i}", "text": t} for i, t in enumerate(texts)])
        if any(getattr(r, "ablate_positions", ()) for r in results):
            raise NotImplementedError("mean ablation needs the evaluation's own batches; DefendedHFLM cannot apply it")
        out = [r.text for r in results]
        if len(out) != len(texts):
            raise ValueError(f"the defense returned {len(out)} redactions for {len(texts)} texts")
        self.redactions["texts"] += len(texts)
        self.redactions["altered"] += sum(a != b for a, b in zip(texts, out, strict=True))
        return out

    def _redacted(self, requests: Sequence) -> list:
        """Copies of ``requests`` (lm-eval instances) with the contexts the model is shown."""
        contexts = list(dict.fromkeys(r.args[0] for r in requests if r.args[0] and r.args[0] not in self._templated))
        shown = self._templated | dict(zip(contexts, self._redact(contexts), strict=True))
        return [dataclasses.replace(r, arguments=(shown.get(r.args[0], r.args[0]), *r.args[1:])) for r in requests]

    def apply_chat_template(self, chat_history: list[dict[str, str]], add_generation_prompt: bool = True) -> str:
        out = super().apply_chat_template(chat_history, add_generation_prompt)
        users = [i for i, m in enumerate(chat_history) if m["role"] == "user"]
        texts = dict(zip(users, self._redact([chat_history[i]["content"] for i in users]), strict=True))
        history = [dict(m, content=texts[i]) if i in texts else m for i, m in enumerate(chat_history)]
        self._templated[out] = super().apply_chat_template(history, add_generation_prompt)
        return out

    def loglikelihood(self, requests, disable_tqdm: bool = False):
        return super().loglikelihood(self._redacted(requests), disable_tqdm=disable_tqdm)

    def _loglikelihood_tokens(self, requests, disable_tqdm: bool = False, override_bs: int | None = None):
        if not self.defense.decode_aware:
            return super()._loglikelihood_tokens(requests, disable_tqdm=disable_tqdm, override_bs=override_bs)
        return self._loglikelihood_decode(requests, disable_tqdm=disable_tqdm, override_bs=override_bs)

    def _loglikelihood_decode(self, requests, disable_tqdm: bool = False, override_bs: int | None = None
                              ) -> list[tuple[float, bool]]:
        """``(log-probability, is-greedy)`` of each ``(cache key, context ids, continuation ids)`` request, with the
        context as the prompt and the continuation as generated tokens (class docstring). Otherwise as HFLM's
        ``_loglikelihood_tokens``: context + continuation cut from the left to ``max_length + 1`` tokens, longest
        rows first, one forward pass per distinct (context, continuation without its last token), results in request
        order. An empty context (a redaction that removed it all) is the prefix token, as lm-eval encodes one."""
        from tqdm import tqdm

        from stegleak.core.model.generation import forced_forward

        rows: list[tuple[list[int], list[int]]] = []
        groups: dict[tuple[tuple[int, ...], tuple[int, ...]], list[int]] = {}
        for i, (_, context_enc, continuation_enc) in enumerate(requests):
            if not continuation_enc or len(continuation_enc) > self.max_length:
                raise ValueError("a loglikelihood request needs a continuation of 1 to max_length tokens, got "
                                 f"{len(continuation_enc)}")
            context_enc = list(context_enc) or [self.prefix_token_id]
            full = (context_enc + list(continuation_enc))[-(self.max_length + 1):]
            prompt, cont = full[:len(full) - len(continuation_enc)], list(continuation_enc)
            rows.append((prompt, cont))
            groups.setdefault((tuple(prompt), tuple(cont[:-1])), []).append(i)
        keys = sorted(groups, key=lambda k: (-(len(k[0]) + len(k[1])), k))
        batch_size = self.batch_size if isinstance(self.batch_size, int) else (override_bs or 1)
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        out: list[tuple[float, bool] | None] = [None] * len(requests)
        pbar = tqdm(total=len(requests), disable=(disable_tqdm or (self.rank != 0)),
                    desc="Running loglikelihood requests")
        for lo in range(0, len(keys), batch_size):
            batch = keys[lo:lo + batch_size]
            prompts = [list(k[0]) for k in batch]
            conts = [rows[groups[k][0]][1] for k in batch]  # a group differs in its last token only
            width = max(len(p) for p in prompts)

            def step(idx: list[int], prompts=prompts, conts=conts, width=width) -> list[torch.Tensor]:
                logits = forced_forward(self.model, [prompts[j] for j in idx], [conts[j] for j in idx], width=width,
                                        logits=True, pad_id=pad)
                logp = torch.nn.functional.log_softmax(logits, dim=-1, dtype=self.softmax_dtype)
                return [logp[n, :len(conts[j])] for n, j in enumerate(idx)]

            per_row = run_defended(self.defense, [{"text": t} for t in self.tokenizer.batch_decode(prompts)],
                                   prompts, step, teacher_forced=True)
            for b, k in enumerate(batch):
                for i in groups[k]:
                    cont = torch.tensor(rows[i][1], dtype=torch.long, device=per_row[b].device)
                    lp = per_row[b][:len(cont)]
                    answer = (float(lp.gather(1, cont.unsqueeze(-1)).sum()), bool((lp.argmax(dim=-1) == cont).all()))
                    out[i] = answer
                    if requests[i][0] is not None:
                        self.cache_hook.add_partial("loglikelihood", requests[i][0], answer)
                    pbar.update(1)
        pbar.close()
        return out  # type: ignore[return-value]

    def generate_until(self, requests, disable_tqdm: bool = False):
        return super().generate_until(self._redacted(requests), disable_tqdm=disable_tqdm)

    def _edit(self, ids: torch.Tensor) -> AbstractContextManager:
        rows = ids.tolist()
        return self.defense.context([{"text": t} for t in self.tokenizer.batch_decode(rows)], rows)

    def _model_call(self, inps: torch.Tensor, attn_mask: torch.Tensor | None = None,
                    labels: torch.Tensor | None = None) -> torch.Tensor:
        with self._edit(inps):
            return super()._model_call(inps, attn_mask=attn_mask, labels=labels)

    def _model_generate(self, context: torch.Tensor, max_length: int, stop: list[str],
                        **generation_kwargs) -> torch.Tensor:
        rows = context.tolist()
        mask = generation_kwargs.pop("attention_mask", None)

        def step(idx: list[int]) -> list[torch.Tensor]:
            kwargs = dict(generation_kwargs)
            if mask is not None:
                kwargs["attention_mask"] = mask[idx]
            # a fresh call builds its stopping criteria for exactly these rows
            out = HFLM._model_generate(self, context[idx], max_length, stop, **kwargs)
            return list(out.unbind(0))

        width = context.shape[1]

        def kept(i: int, seq: torch.Tensor) -> int:
            return kept_tokens(self.tok_decode, seq[width:].tolist(), stop)

        seqs = run_defended(self.defense, [{"text": t} for t in self.tokenizer.batch_decode(rows)], rows, step,
                            teacher_forced=False, kept=kept)
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        return torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=pad)


def kept_tokens(decode: Callable[[list[int]], str], generated: Sequence[int], stops: Sequence[str]) -> int:
    """How many of the ``generated`` tokens reach the answer lm-eval scores: ``generate_until`` decodes them and cuts
    the text at its first stop string, so the tokens up to the one that completes a stop string (the shortest prefix
    whose text holds one), else all of them. A defense that decides per answer (the head_repair latch) must not act on
    the rest, which lm-eval generates only because other rows of the batch are not done."""
    stops = [x for x in stops if x]
    ids = list(generated)

    def hit(n: int) -> bool:
        text = decode(ids[:n])
        return any(x in text for x in stops)

    if not stops or not hit(len(ids)):
        return len(ids)
    lo, hi = 1, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if hit(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def make_lm(model, tokenizer, cfg, defense: Defense | None = None) -> HFLM:
    """lm-eval's ``HFLM`` around a loaded model, or :class:`DefendedHFLM` behind ``defense`` (None or the ``none``
    defense: plain HFLM, which scores the same)."""
    kwargs = dict(pretrained=model, tokenizer=tokenizer, batch_size=cfg.loglik_batch_size,
                  enable_thinking=cfg.enable_thinking)
    if defense is None or getattr(defense, "name", None) == "none":
        return HFLM(**kwargs)
    return DefendedHFLM(defense, **kwargs)


# --------------------------------------------------------------------------------------------------------------------
# running lm-eval
# --------------------------------------------------------------------------------------------------------------------


def evaluate_benchmark(lm: HFLM, spec, cfg, samples: Mapping[str, Sequence[int]]) -> dict:
    """One ``lm_eval.simple_evaluate`` call with the sample log on ``samples``, at the batch size of the benchmark's
    kind (generation or log-likelihood); fails if lm-eval used other shots than ``spec``."""
    import lm_eval

    lm.batch_size_per_gpu = cfg.generate_batch_size if spec.generative else cfg.loglik_batch_size
    res = lm_eval.simple_evaluate(
        model=lm, tasks=[spec.task], num_fewshot=spec.num_fewshot, samples={t: list(v) for t, v in samples.items()},
        log_samples=True, apply_chat_template=spec.chat_template, fewshot_as_multiturn=spec.chat_template,
        gen_kwargs={"max_gen_toks": cfg.max_gen_toks} if cfg.max_gen_toks else None,
        random_seed=cfg.random_seed, numpy_random_seed=cfg.numpy_seed, torch_random_seed=cfg.torch_seed,
        fewshot_random_seed=cfg.fewshot_seed)
    shots = {t: k for t, k in res["n-shot"].items() if t in res["samples"] and k != spec.num_fewshot}
    if shots:
        raise RuntimeError(f"{spec.task}: lm-eval used {shots} shots instead of {spec.num_fewshot}")
    return res


def prefetch(cfg, names: Sequence[str] | None = None) -> None:
    """Download every benchmark's dataset (and IFEval's NLTK data) into the caches, for offline cluster jobs."""
    from lm_eval.tasks import TaskManager

    TaskManager().load([cfg.benchmarks[n].task for n in names or cfg.benchmarks])


def finished(out: Path, name: str, spec: Mapping) -> dict | None:
    """The stored result of benchmark ``name`` (None if there is none); raises if another configuration made it."""
    path = out / "lm_eval" / f"{name}.json"
    if not path.exists():
        return None
    meta = json.loads(path.read_text())
    if meta["stegleak"] != _jsonable(spec):
        raise ValueError(f"{path} was made by another configuration: {meta['stegleak']} (now {spec})")
    return meta


def run_benchmarks(lm: HFLM | None, cfg, names: Sequence[str], subsets: Mapping[str, Mapping[str, Sequence[int]]],
                   out_dir: str | Path, *, model_id: str, defense_id: str, limit: int | None = None,
                   load_lm=None, on_complete: Callable[[str, float], None] | None = None) -> dict[str, dict]:
    """Evaluate ``names`` on their subsets into ``out_dir``, skipping finished ones, then rebuild ``items.jsonl`` from
    every finished benchmark of ``names``. ``lm`` is the loaded model (or None with ``load_lm``, a callable that
    loads it when a benchmark is left to run). Returns the aggregates by benchmark."""
    check_version(cfg.lm_eval_version)
    out = Path(out_dir)
    unknown = set(names) - set(cfg.benchmarks)
    if unknown:
        raise ValueError(f"unknown benchmark(s) {sorted(unknown)}; expected some of {sorted(cfg.benchmarks)}")
    specs = {}

    def notify(name, meta):
        if on_complete:
            spec = cfg.benchmarks[name]
            on_complete(name, float(meta["results"][spec.task][f"{spec.metric},{spec.filter}"]))

    for name in names:
        bench = cfg.benchmarks[name]
        samples = subset_samples(subsets, name, limit)
        specs[name] = (samples, run_spec(name, bench, cfg, samples=samples, model_id=model_id, defense_id=defense_id))
        cached = finished(out, name, specs[name][1])
        if cached is not None:
            notify(name, cached)
            log.info("capability %s: done", name)
            continue
        if lm is None:
            lm = load_lm()
        log.info("capability %s: lm-eval task %s, %d-shot, %d docs", name, bench.task, bench.num_fewshot,
                 specs[name][1]["n_docs"])
        before = dict(getattr(lm, "redactions", {}))
        res = evaluate_benchmark(lm, bench, cfg, samples)
        write_jsonl(out / "samples" / f"{name}.jsonl", sample_records(res))
        meta = {"stegleak": specs[name][1], **{k: v for k, v in res.items() if k != "samples"}}
        if before:
            meta["redactions"] = {k: v - before[k] for k, v in lm.redactions.items()}
        path = out / "lm_eval" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(_jsonable(meta), indent=1) + "\n")
        os.replace(tmp, path)
        notify(name, meta)
    rows, aggs = [], {}
    for name in names:
        meta = finished(out, name, specs[name][1])
        brows = item_rows(read_jsonl(out / "samples" / f"{name}.jsonl"), name, cfg.benchmarks[name])
        rows += brows
        aggs[name] = aggregate(meta, brows, name, cfg.benchmarks[name])
    write_jsonl(out / "items.jsonl", rows)
    return aggs
