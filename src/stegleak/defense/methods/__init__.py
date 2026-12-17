"""Stage 3 defense types: one folder per type (``<type>/method.py`` is what the loader imports by the config's
``type``), shared code in ``common/``, the CLI in ``cli.py`` (``python -m stegleak.defense.methods``). Code another
defense could reuse goes in ``common/``; code that implements one defense stays in that defense's folder."""
