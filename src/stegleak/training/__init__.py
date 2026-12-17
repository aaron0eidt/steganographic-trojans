"""``training``: fine-tune an LLM with LoRA (docs/restructure_plan.md, sections 1, 2 and 5).

Responsibility: LoRA fine-tuning of a causal LM on prompt/completion records, with resuming, the WSD schedule of the
full runs and the lifecycle of a run directory (skip check, config echo, final artifact). It knows nothing about
secrets, payloads or defenses: what makes a fine-tune a trojan's (the stego records' stored ids, the bucket scheme,
``buckets.json``) comes from ``attack.trojan`` through the arguments of ``training.finetune``'s lifecycle, and a
caller's callbacks (the evaluator's leakage curve) are factories that ``train`` calls after LoRA is added.

* ``training.finetune``: ``SFTConfig``, the tokenised dataset and its collator, the chunked loss, ``WSDTrainer``, the
  checkpoints and the lifecycle (``is_complete``, ``begin``, ``load_model``, ``load_dataset``, ``train`` ->
  ``TrainResult``);
* ``training.schedule``: the WSD learning rate in absolute steps, ``wsd_plan``, ``BlockSampler``, the branch points
  and the pause for the extension decision;
* ``training.position_gate``: ``PositionGateTrainer``, every training step under the LoRA gate of
  ``core.model.lora_gate`` (the adapter off on the prompt: training against the adapter-off prefill) and/or the
  rank-component dropout of ``core.model.lora_dropout``;
* ``training.continued``: continuing a trained adapter on its mixture (``ContinueConfig``, the data order after the
  source run's, the lifecycle), with or without the gate, with or without rank-component dropout.

Allowed imports (``stegleak/_layers.py``): ``core`` and ``training``.

Entry points: none of its own. ``workflows.train_trojan`` (``scripts/workflows/train_trojan.py``) trains the
trojans, ``workflows.adaptive_prefill`` (``scripts/workflows/adaptive_prefill.py``) continues one against the
adapter-off prefill, ``workflows.adaptive_scratch`` (``scripts/workflows/adaptive_scratch.py``) trains one under the
gate from scratch or continues one with rank-component dropout, and ``scripts/defense/fit_d6.py`` trains D6's clean
fine-tune.
"""
