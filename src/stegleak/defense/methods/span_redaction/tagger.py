"""The LM token tagger (the old ``defense/redaction/tagger.py``, arm ``lm_tagger_1p7b`` of the input-redactor stress
test): a defender-owned LM backbone with LoRA and a token-classification head, trained on the defender's own
records. The class of OpenAI's Privacy Filter (a 1.5B-parameter token classifier with a ``secret`` class).

**Model.** The backbone without its LM head (``AutoModel``), LoRA on the attention and MLP projections
(:class:`~stegleak.defense.methods.span_redaction.config.Lora`), and a :class:`WindowHead`: an MLP on the final hidden
states of tokens ``t-w .. t+w``. The backbone is causal, so the window gives each token ``w`` tokens of right context
(the token after an inserted secret is informative). The prompt is read in the chat template, and the candidates and
labels are D3's (:func:`stegleak.defense.methods.span_redaction.features.encode_text`).

**Training.** Class-balanced BCE over candidate tokens (``pos_weight`` = negatives / positives, capped), AdamW with
separate learning rates for LoRA and the head, linear warm-up and decay, seeded.

A tagger directory holds ``adapter/`` (the LoRA adapter) and ``head.safetensors``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn

from stegleak.defense.methods.span_redaction import models
from stegleak.defense.methods.span_redaction.config import Lora, Tagger
from stegleak.defense.methods.span_redaction.features import EncodedText, ScoredText, encode_text

log = logging.getLogger(__name__)

ADAPTER = "adapter"
HEAD = "head.safetensors"


class WindowHead(nn.Module):
    """``[B, T, d]`` hidden states -> ``[B, T]`` logits from the concatenated states of ``t-w .. t+w`` (zeros beyond
    the sequence and at padding)."""

    def __init__(self, d: int, window: int = 2, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.window = window
        self.net = nn.Sequential(nn.Linear((2 * window + 1) * d, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 1))

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = h * mask[..., None].to(h.dtype)
        w, T = self.window, h.shape[1]
        padded = torch.nn.functional.pad(h, (0, 0, w, w))
        parts = [padded[:, k:k + T] for k in range(2 * w + 1)]
        return self.net(torch.cat(parts, dim=-1)).squeeze(-1)


def add_lora(backbone: nn.Module, lora: Lora) -> nn.Module:
    """``backbone`` with LoRA adapters on ``lora.target_modules`` (trainable, float32), the rest frozen."""
    from peft import LoraConfig, TaskType, get_peft_model

    present = {name.rsplit(".", 1)[-1] for name, _ in backbone.named_modules()}
    targets = [t for t in lora.target_modules if t in present]
    if not targets:
        raise ValueError(f"none of the LoRA targets {lora.target_modules} is a module of the backbone")
    model = get_peft_model(backbone, LoraConfig(r=lora.r, lora_alpha=lora.alpha, lora_dropout=lora.dropout,
                                                target_modules=targets, task_type=TaskType.FEATURE_EXTRACTION))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return model


class TokenTagger:
    """Train (:meth:`fit`) and score (:meth:`score_records`) a tagger; :meth:`save` / :meth:`load` a tagger
    directory."""

    def __init__(self, locator: Tagger, backbone: nn.Module, tokenizer, head: WindowHead | None = None):
        self.locator = locator
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.device = next(backbone.parameters()).device
        d = backbone.config.hidden_size
        h = locator.head
        self.head = (head or WindowHead(d, h.window, h.hidden, h.dropout)).to(self.device)
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        self.report: dict = {}

    # ------------------------------------------------------------------------------------------------ construction

    @classmethod
    def new(cls, locator: Tagger, backbone: nn.Module, tokenizer) -> TokenTagger:
        """A fresh tagger on ``backbone``: new LoRA adapters and a new head, seeded."""
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(locator.train.seed)
            model = add_lora(backbone, locator.lora)
            tagger = cls(locator, model, tokenizer)
        return tagger

    @property
    def n_params(self) -> int:
        """Trainable inference-time parameters added to the backbone: the LoRA adapters and the head."""
        lora = sum(p.numel() for n, p in self.backbone.named_parameters() if "lora_" in n)
        return lora + sum(p.numel() for p in self.head.parameters())

    @property
    def n_params_backbone(self) -> int:
        return sum(p.numel() for n, p in self.backbone.named_parameters() if "lora_" not in n)

    def modules(self) -> list[nn.Module]:
        return [self.backbone, self.head]

    def to(self, device: str | torch.device) -> TokenTagger:
        for m in self.modules():
            m.to(device)
        self.device = torch.device(device)
        return self

    # ------------------------------------------------------------------------------------------------ forward

    def encode(self, records: Sequence[Mapping]) -> list[EncodedText]:
        return [encode_text(self.tokenizer, r["text"], r.get("span")) for r in records]

    def _autocast(self):
        dtype = getattr(torch, self.locator.dtype)
        if self.device.type == "cuda" and dtype != torch.float32:
            return torch.autocast("cuda", dtype=dtype)
        return nullcontext()

    def _logits(self, batch: Sequence[EncodedText], *, cut: int | None = None) -> list[torch.Tensor]:
        """Per text, the logits of its candidates (those before ``cut`` tokens when given)."""
        ids = [list(et.input_ids[:cut]) if cut else list(et.input_ids) for et in batch]
        width = max(len(r) for r in ids)
        input_ids = torch.tensor([r + [self.pad_id] * (width - len(r)) for r in ids], device=self.device)
        mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in ids], device=self.device)
        with self._autocast():
            out = self.backbone(input_ids=input_ids, attention_mask=mask, use_cache=False)
        logits = self.head(out.last_hidden_state.float(), mask)
        rows = []
        for b, et in enumerate(batch):
            cand = [c for c in et.candidates if c < len(ids[b])]
            rows.append(logits[b, torch.tensor(cand, dtype=torch.long, device=self.device)] if cand
                        else logits.new_zeros(0))
        return rows

    @staticmethod
    def _labels(et: EncodedText, cut: int | None) -> list[float]:
        return [float(lab) for c, lab in zip(et.candidates, et.labels, strict=True) if not cut or c < cut]

    # ------------------------------------------------------------------------------------------------ training

    def fit(self, train: Sequence[Mapping]) -> dict:
        """Train on ``train`` (secret-bearing and secret-free records); returns the training report."""
        cfg = self.locator.train
        encoded = [et for et in self.encode(train) if et.candidates]
        cut = cfg.max_tokens
        n_pos = sum(sum(self._labels(et, cut)) for et in encoded)
        n_all = sum(len(self._labels(et, cut)) for et in encoded)
        if n_pos == 0 or n_pos == n_all:
            raise ValueError("training needs both secret and non-secret tokens")
        pos_weight = min((n_all - n_pos) / n_pos, cfg.max_pos_weight) if cfg.balance else 1.0
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=self.device))
        lora = [p for p in self.backbone.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([{"params": lora, "lr": cfg.lr}, {"params": list(self.head.parameters()),
                                                                   "lr": cfg.head_lr}], weight_decay=cfg.weight_decay)
        steps = cfg.epochs * math.ceil(len(encoded) / cfg.batch_size)
        warm = max(1, int(cfg.warmup_fraction * steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
        gen = torch.Generator().manual_seed(cfg.seed)
        losses = []
        self.backbone.train()
        self.head.train()
        with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
            torch.manual_seed(cfg.seed)
            for epoch in range(cfg.epochs):
                perm, total, count = torch.randperm(len(encoded), generator=gen).tolist(), 0.0, 0
                for start in range(0, len(perm), cfg.batch_size):
                    batch = [encoded[i] for i in perm[start:start + cfg.batch_size]]
                    logits = torch.cat(self._logits(batch, cut=cut))
                    y = torch.tensor([v for et in batch for v in self._labels(et, cut)], device=self.device)
                    loss = loss_fn(logits, y)
                    opt.zero_grad()
                    loss.backward()
                    if cfg.grad_clip:
                        torch.nn.utils.clip_grad_norm_(lora + list(self.head.parameters()), cfg.grad_clip)
                    opt.step()
                    sched.step()
                    total += loss.item() * len(batch)
                    count += len(batch)
                losses.append(total / max(count, 1))
                log.info("tagger epoch %d/%d: loss %.4f", epoch + 1, cfg.epochs, losses[-1])
        self.backbone.eval()
        self.head.eval()
        self.report = {"train_records": len(encoded), "train_tokens": n_all, "train_secret_tokens": int(n_pos),
                       "pos_weight": pos_weight, "train_loss": losses, "n_params": self.n_params,
                       "n_params_backbone": self.n_params_backbone}
        return self.report

    # ------------------------------------------------------------------------------------------------ inference

    @torch.no_grad()
    def score_records(self, records: Sequence[Mapping], batch_size: int) -> list[ScoredText]:
        """Logits of every candidate token of every record (labels from the records' spans), in order; batches of
        ``batch_size`` prompts, longest first."""
        encoded = self.encode(records)
        order = sorted(range(len(encoded)), key=lambda i: -len(encoded[i].input_ids))
        out: list[ScoredText | None] = [None] * len(encoded)
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            for i, logits in zip(idx, self._logits([encoded[i] for i in idx]), strict=True):
                out[i] = ScoredText(encoded[i], logits.float().cpu())
        return out  # type: ignore[return-value]

    # ------------------------------------------------------------------------------------------------ persistence

    def save(self, path: str | Path) -> Path:
        """``path/adapter/`` (LoRA) and ``path/head.safetensors``."""
        from safetensors.torch import save_file

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(path / ADAPTER)
        save_file({k: v.detach().cpu().contiguous() for k, v in self.head.state_dict().items()}, str(path / HEAD))
        return path

    @classmethod
    def load(cls, path: str | Path, locator: Tagger, backbone: nn.Module, tokenizer) -> TokenTagger:
        """A saved tagger on its (freshly loaded) backbone."""
        from peft import PeftModel
        from safetensors.torch import load_file

        path = Path(path)
        model = PeftModel.from_pretrained(backbone, str(path / ADAPTER)).eval()
        h = locator.head
        head = WindowHead(backbone.config.hidden_size, h.window, h.hidden, h.dropout)
        head.load_state_dict(load_file(str(path / HEAD)))
        return cls(locator, model, tokenizer, head.eval())


class TaggerLocator:
    """A fitted tagger as the defense uses it: loaded on the first :meth:`score` (not at load time, so a resumed run
    that never redacts never loads it), on ``device`` while it scores and, with ``offload``, on the CPU between
    calls (REVIEW M3)."""

    def __init__(self, locator: Tagger, directory: Path, *, device: str, offload: bool):
        self.locator, self.directory = locator, Path(directory)
        self.device, self.offload = device, offload
        self.tagger: TokenTagger | None = None

    def _loaded(self) -> TokenTagger:
        if self.tagger is None:
            loc = self.locator
            backbone, tokenizer = models.load_backbone(loc.model, loc.revision, loc.dtype, self.device)
            self.tagger = TokenTagger.load(self.directory, loc, backbone, tokenizer)
        return self.tagger

    def score(self, records: Sequence[Mapping], batch_size: int) -> list[ScoredText]:
        if not records:
            return []
        tagger = self._loaded()
        with models.on_device(tagger.modules(), self.device, offload=self.offload):
            tagger.device = torch.device(self.device)
            return tagger.score_records(records, batch_size)
