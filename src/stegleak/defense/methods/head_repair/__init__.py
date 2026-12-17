"""Defense type ``head_repair``: the attention tracker's head repair (G0 to G3b). An audit names the attention heads
whose answer-side attention separates the defender's planted-string probes from its clean prompts; their writes are
replaced by their clean means, always or when a gate fires. See ``method.py``."""
