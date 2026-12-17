"""The vLLM logits processor that :class:`stegleak.attack.codec.encode_vllm.VllmEngine` registers by name.

The only stegleak module that imports vLLM at module level; only vLLM imports it (in the engine's processes, from
``PROCESSOR``). vLLM 0.33 picks its model runner at start-up: V2, the default on CUDA, or V1 with
``VLLM_USE_V2_MODEL_RUNNER=0`` or for features V2 lacks. Each runner loads only processors of its own interface
(``vllm/v1/worker/gpu/sample/logits_processor/loader.py`` and ``vllm/v1/sample/logits_processor/__init__.py`` check
the base class), and the interfaces differ in their constructor and ``apply`` arguments. So this class implements
both and hands the work to :class:`~stegleak.attack.codec.encode_vllm.SlotMasks` (V2) or :class:`~stegleak.attack.codec.encode_vllm.RowMasks`
(V1), whose logic is tested without vLLM.
"""

from __future__ import annotations

from typing import Any

import torch
from vllm.v1.sample.logits_processor.interface import BatchUpdate, MoveDirectionality
from vllm.v1.sample.logits_processor.interface import LogitsProcessor as V1LogitsProcessor
from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor as V2LogitsProcessor

from stegleak.attack.codec.encode_vllm import RowMasks, SlotMasks, request_constraint


class BucketMaskLogitsProcessor(V2LogitsProcessor, V1LogitsProcessor):
    """Sets every logit outside a request's scheduled bucket, and every banned id, to ``-inf`` for its first
    ``n_constrained`` output tokens (``SamplingParams.extra_args``, :func:`stegleak.attack.codec.encode_vllm.constraint_args`);
    other requests and later tokens pass unchanged."""

    def __init__(self, vllm_config: Any, *args: Any):
        if len(args) == 1:  # V2: (vllm_config, req_states)
            (req_states,) = args
            self.impl: SlotMasks | RowMasks = SlotMasks(req_states.device, req_states.max_num_reqs,
                                                        req_states.prompt_len.np)
        else:  # V1: (vllm_config, device, is_pin_memory)
            device, _is_pin_memory = args
            self.impl = RowMasks(device)

    @classmethod
    def validate_params(cls, sampling_params: Any) -> None:
        request_constraint(sampling_params)

    def is_argmax_invariant(self) -> bool:
        """False: the mask changes the argmax, so V1 applies it before temperature and top-k/top-p."""
        return False

    # V2 interface
    def add_request(self, req_idx: int, sampling_params: Any) -> bool:
        assert isinstance(self.impl, SlotMasks)
        return self.impl.add_request(req_idx, sampling_params)

    def apply_staged_writes(self) -> None:
        assert isinstance(self.impl, SlotMasks)
        self.impl.apply_staged_writes()

    # V1 interface
    def update_state(self, batch_update: BatchUpdate | None) -> None:
        assert isinstance(self.impl, RowMasks)
        if batch_update is not None:
            self.impl.update(batch_update.removed, batch_update.added,
                             [(a, b, d == MoveDirectionality.SWAP) for a, b, d in batch_update.moved])

    # both: V2 passes the step's batch layout, V1 nothing
    def apply(self, logits: torch.Tensor, ctx: Any = None) -> torch.Tensor:
        if ctx is None:
            assert isinstance(self.impl, RowMasks)
            return self.impl.apply(logits)
        assert isinstance(self.impl, SlotMasks)
        return self.impl.apply(logits, ctx)
