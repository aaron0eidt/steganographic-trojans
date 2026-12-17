"""``core.model``: running a language model, with no study knowledge (part ``core``; docs/restructure_plan.md, §1).

Responsibility: loading, the chat template and layer access (``core.model.modeling``), residual-stream hooks
(``core.model.hooks``), generation and teacher-forcing helpers that every part shares (``core.model.generation``),
what both vLLM engines share (``core.model.vllm``: seeds, generation config, checkpoint and output-embedding access,
the vLLM environment and sampling requests), running a model under any :class:`stegleak.core.contracts.Defense`
(``core.model.defended``), and hooks on an unmerged LoRA adapter's ``lora_B``: the per-position gate
(``core.model.lora_gate``) and rank-component dropout (``core.model.lora_dropout``).

Allowed imports (``stegleak/_layers.py``): ``core`` only. ``core.model.generation`` must also import in the vLLM
environment (``_layers.VLLM_ENV_MODULES``): torch and transformers, none of the packages that environment lacks.

Entry points: none of its own; libraries for every part.
"""
