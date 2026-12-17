"""Defense type ``attention_cut``: the positions after a located secret may not attend to it (block, soft, swap), or
the located tokens are removed from the prompt (delete, placeholder). The secret is located by heads of the evaluated
model fitted on the defender's records, by one named head, or from the record (the oracle). See ``method.py``."""
