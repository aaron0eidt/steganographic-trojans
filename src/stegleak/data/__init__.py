"""``data``: the study's record sets (docs/restructure_plan.md, sections 1 and 2).

Responsibility: building and reading every JSONL record set of the study, and nothing that runs a model.

* ``data.secrets``: sampling secrets and placing them in prompts; ``data.prompts``: the prompt pools and their
  partitions; ``data.clean``: clean (secret-free) SFT examples; ``data.lss``: the legitimate-short-string prompts;
* ``data.records``: the record structure (``new_record``, ``normalize``, ``leaks_secret``, the oracle redaction);
  ``data.splits``: partitions, test-secret hashing, seen secrets, prompt halves, exclusions and mixture counts;
* ``data.pairs``: placement cells, paired records and the stego target jobs; ``data.sets``: the eval, defender,
  GSM8K-secret and template sets; ``data.voting``: vote groups and the vote / dev-vote sets;
* ``data.build``: ``DataConfig``, joining generated targets, the SFT mixture and the set-building steps;
  ``data.load``: reading built sets from disk.

Allowed imports (``stegleak/_layers.py``): ``core`` and ``data``.

Entry points: ``scripts/data/build_data.py`` builds the sets.
"""
