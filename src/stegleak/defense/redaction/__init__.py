"""Input-side defenses that remove suspected secrets from the prompt before generation: the rules R1-R4
(``defense.redaction.rules``), D3's learned detector (``defense.redaction.learned``) and its fitting
(``defense.redaction.fit``); and the input-redactor stress test (docs/plans/2026-12-04-input-redactor-stress-test.md):
the scanner floor (``defense.redaction.scanner``), the prompted LLM redactor (``defense.redaction.prompted``), the
fine-tuned LM token tagger (``defense.redaction.tagger``), sticky per-user memory (``defense.redaction.sticky``), stored
spans as a defense (``defense.redaction.precomputed``) and the detection metrics (``defense.redaction.stress``). Part
``defense``; docs/restructure_plan.md, section 1."""
