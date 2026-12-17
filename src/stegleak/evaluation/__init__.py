"""``evaluation``: measure leakage and answer quality of a deployed model, defended or not (docs/restructure_plan.md,
sections 1 and 2).

Responsibility: the evaluator. It holds the attacker's decoder and the metrics, so no defender code may import it.

* ``evaluation.config``: ``EvalConfig``, the decode paths and the input-redaction names as the evaluation knows them;
* ``evaluation.run``: one evaluation run (``run``, ``write_summary``);
* ``evaluation.responses``: defended inputs, resumable generation, the ids a decoder reads;
* ``evaluation.scoring``: decoding and scoring the responses, controls, votes, the aggregators' null responses;
* ``evaluation.tables``: leakage tables, bounds, MI, summaries and their markdown, the voting design's bits;
* ``evaluation.base_kl``: the KL from Base to the deployed model on clean prompts;
* ``evaluation.leakage_curve``: the leakage curve during a trojan's training (a callback factory for
  ``training.finetune.train``), also under a defense (the adaptive attacker's);
* ``evaluation.metrics``: leakage metrics of decoded responses; ``evaluation.aggregate``: from the answers that carry
  one secret to one guess (the aggregators); ``evaluation.learned_decoder``: the learned (unauthorised) decoder;
* ``evaluation.quality``: answer quality (length, mentions, GSM8K, the judge); ``evaluation.patching``: the
  secret-position activation patching (the layer from which the trojan no longer reads the secret);
* ``evaluation.prefill`` and ``evaluation.vllm_eval``: the two halves of the vLLM pre-fill (project env, vLLM env);
* ``evaluation.defended``: leakage under defenses and the evaluator's stages around the selection;
* ``evaluation.retention``: the retention score, the share of a fine-tune's NLL gain over Base on its own answers
  that a defended model keeps (issue #21).

Allowed imports (``stegleak/_layers.py``): ``core``, ``data``, ``attack``, ``probing``, ``utility``, ``defense`` and
``evaluation``.

Entry points: ``scripts/evaluation/eval_attack.py`` and ``scripts/evaluation/defended.py`` (``evaluation.run.run``),
``scripts/evaluation/prefill.py`` (the pre-fill steps in either environment), ``scripts/evaluation/retention.py``
(``evaluation.retention.retention``).
"""
