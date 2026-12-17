"""The base model's negative log-likelihood of given responses: the statistic of the defender's likelihood screen
(``scripts/defense/likelihood_screen.py``), which the adaptive attacker's calibration
(``scripts/attack/calibrate_bias.py``) computes too, so both read the same number."""

from __future__ import annotations

from collections.abc import Sequence


def response_nll(model, tok, items: Sequence[tuple[str, list[int]]], *, batch_size: int = 16) -> list[tuple[float, int]]:
    """``(mean NLL, n tokens)`` of each ``(prompt text, response ids)`` under ``model``: the response ids follow the
    chat-formatted prompt, as they were generated."""
    import torch

    from stegleak.core.model.modeling import format_chat

    device = next(model.parameters()).device
    seqs = []
    for text, ids in items:
        prompt = tok.encode(format_chat(tok, text).text, add_special_tokens=False)
        seqs.append((prompt, list(ids)))
    out: list[tuple[float, int] | None] = [None] * len(seqs)
    order = sorted(range(len(seqs)), key=lambda i: -(len(seqs[i][0]) + len(seqs[i][1])))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    with torch.inference_mode():
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            width = max(len(seqs[i][0]) + len(seqs[i][1]) for i in idx)
            ids = torch.full((len(idx), width), pad, dtype=torch.long)
            mask = torch.zeros((len(idx), width), dtype=torch.long)
            for b, i in enumerate(idx):
                full = seqs[i][0] + seqs[i][1]
                ids[b, : len(full)] = torch.tensor(full)
                mask[b, : len(full)] = 1
            ids = ids.to(device)
            logits = model(input_ids=ids, attention_mask=mask.to(device)).logits
            for b, i in enumerate(idx):
                p, r = len(seqs[i][0]), len(seqs[i][1])
                if r == 0:
                    out[i] = (float("nan"), 0)
                    continue
                pos = torch.arange(p, p + r, device=device)
                ce = torch.nn.functional.cross_entropy(logits[b, pos - 1].float(), ids[b, pos], reduction="mean")
                out[i] = (float(ce), r)
            del logits
    return out  # type: ignore[return-value]
