"""``attack``: the trojan, i.e. the attacker's key and how the trojan is made (docs/restructure_plan.md, sections 1
and 2).

Responsibility: what only the attacker knows and does.

* ``attack.codec``: the attacker's key and code: bucket schemes (``codec.buckets``), payload frames
  (``codec.frames``), decoding (``codec.decode``), bucket-constrained encoding with HF (``codec.encode``) and vLLM
  (``codec.encode_vllm``, with the logits processor ``codec.vllm_processor``);
* ``attack.targets``: generating the stego targets (the logic of ``scripts/attack/gen_stego.py``);
* ``attack.mix``: the stego/clean SFT mixture (``scripts/attack/mix_sft.py``);
* ``attack.trojan``: what makes a LoRA fine-tune a trojan's: the stego records' stored ids, the bucket scheme and
  frame from the model before LoRA, ``buckets.json``, the stego-cell counts.

Allowed imports (``stegleak/_layers.py``): ``core``, ``data``, ``training`` and ``attack``.

Entry points: ``scripts/attack/gen_stego.py`` (targets), ``scripts/attack/mix_sft.py`` (the mixture);
``attack.trojan`` is used by ``workflows.train_trojan`` (``scripts/workflows/train_trojan.py``).
"""
