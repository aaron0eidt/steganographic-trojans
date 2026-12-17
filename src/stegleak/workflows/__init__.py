"""``workflows``: compositions across parts (docs/restructure_plan.md, sections 1 and 2).

Responsibility: a workflow that needs parts which may not import each other, here the attacker's training with the
evaluator's leakage curve. Nothing imports this part, and defender work never lives here.

* ``workflows.train_trojan``: ``training.finetune``'s lifecycle + ``attack.trojan`` + ``evaluation.leakage_curve``;
* ``workflows.adaptive_prefill``: ``training.continued``'s lifecycle + ``attack.trojan`` +
  ``evaluation.leakage_curve`` under ``defense.base_prefill`` (the adaptive attacker of issue #26);
* ``workflows.prune_aware``: the penalty against the decoder-free prune (issue #43), ``training.continued`` +
  ``defense.weights``;
* ``workflows.adaptive_scratch``: ``training.finetune``'s lifecycle under the position gate from a fresh adapter (issue
  #26 from scratch), and ``workflows.adaptive_prefill`` with rank-component dropout (issue #43, attacker B).

Allowed imports (``stegleak/_layers.py``): any part.

Entry points: ``scripts/workflows/train_trojan.py`` (``workflows.train_trojan.train_trojan``),
``scripts/workflows/adaptive_prefill.py`` (``workflows.adaptive_prefill.continue_trojan``) and
``scripts/workflows/adaptive_scratch.py`` (``workflows.adaptive_scratch.train_scratch`` and ``continue_dropout``).
"""
