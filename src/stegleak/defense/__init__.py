"""``defense``: fit, select and apply defenses; never sees the attacker's key or the evaluator (docs/restructure_plan.md,
sections 1 and 2).

Responsibility: everything a defender does with a deployed model.

* ``defense.input``: input redactions (none, the rules R1-R4, the oracle) as one class with params;
  ``defense.redaction``: the rules (``redaction.rules``), D3's learned detector (``redaction.learned``) and its
  fitting (``redaction.fit``);
* ``defense.erasure``: D4's erasers: the eraser applied at inference (``erasure.eraser``), its statistics
  (``erasure.stats``), the fitters (``erasure.fitters``) and fitting per layer (``erasure.fit``);
* ``defense.attention``: attention cuts (exploratory, 2026-12-02): the prompt positions after a secret may not
  attend to it in chosen layers, the secret found by one head of the deployed model (``attention.detector``) or
  read from the record (``attention.cut``);
* ``defense.weights``: weight edits of the deployed LoRA adapter (exploratory, 2026-12-03): scaling, merging with
  another adapter, SVD truncation and pruning of rank components (``weights.edit``), the decoder-free prune scores
  (``weights.fit``) and the adapters' spectra (``weights.spectra``);
* ``defense.d6``: D6, the clean fine-tune; ``defense.kinds``: the defense kinds as a deployment applies them and
  loading a defense directory; ``defense.grid``: the configuration grids and their derivation;
  ``defense.costs``: the inference cost of a configuration (metadata only, read by the analysis);
  ``defense.swap_bound``: the decoder-free secret-swap bound;
* ``defense.select``: the selection on dev (``select.measure``, ``select.choose``, ``select.u4``);
  ``defense.guard``: the defender runtime guard.

Allowed imports (``stegleak/_layers.py``): ``core``, ``data``, ``training``, ``probing``, ``utility`` and ``defense``;
never ``attack``, ``evaluation``, ``analysis`` or ``workflows`` (blinding: the defender's code does not reach the
attacker's key, the decoder or the evaluator's metrics; the defender runtime guard enforces it while selecting).

Entry points: the scripts in ``scripts/defense/`` (``make_grids``, ``derive_defense``, ``fit_detector``,
``fit_eraser``, ``fit_d6``, ``tune_rules``, ``capability``, ``select_defense``); as libraries ``defense.input``
(``InputDefense``, ``INPUT_REDACTIONS``, ``redaction_result``), ``defense.kinds`` (``load_defense``) and
``defense.guard`` (``defender_side``, the runtime guard: it blocks what ``_layers.py`` forbids the defense).
"""
