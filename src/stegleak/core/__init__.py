"""``core``: infrastructure with no study knowledge (docs/restructure_plan.md, sections 1 and 2).

Responsibility: what every part uses and nothing in it knows about secrets, payloads, trojans or defenses as
research objects: the contracts the parts share (``core.contracts``: the ``Defense`` protocol, ``RedactionResult``),
span arithmetic on character spans (``core.spans``), files, configs and run directories (``core.io``) and running a
model (``core.model``: loading, hooks, generation helpers, what both vLLM engines share, a model under any
``Defense``, a per-position gate on a LoRA adapter).

Allowed imports (``stegleak/_layers.py``): ``core`` only. Every other part may import it.

Entry points: none of its own (no script runs a ``core`` module); its modules are libraries: ``core.contracts``,
``core.spans``, ``core.io``, ``core.model.modeling``, ``core.model.hooks``, ``core.model.generation``,
``core.model.vllm``, ``core.model.defended``, ``core.model.lora_gate``.
"""
