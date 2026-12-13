#!/usr/bin/env python
"""Inkling 2 Mini's cached loop messages match the eager path on CUDA."""

import torch
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageAttentionResidual

from halo.models.families import inkling2
from tests.common.harness import gpu_test_main, record_check


def _run(dtype, cached):
    torch.manual_seed(71)
    config = Inkling2LoopTextConfig(hidden_size=64, num_hidden_layers=18, loop_layer_index_start=6, loop_layer_index_end=18)
    module = Inkling2LoopMessageAttentionResidual(config).cuda()
    torch.nn.init.normal_(module.query)
    blocks = torch.randn(1, 128, 4, 64, device="cuda", dtype=dtype, requires_grad=True)
    partial = torch.randn(1, 128, 64, device="cuda", dtype=dtype, requires_grad=True)
    cache = {"entry": None}
    token = inkling2._LOOP_MESSAGE_CACHE.set(cache if cached else None)
    try:
        messages = [inkling2._message_attention_residual_forward(module, blocks, partial, i) for i in range(12)]
        if cached:
            assert cache["entry"] is not None
    finally:
        inkling2._LOOP_MESSAGE_CACHE.reset(token)
    output = torch.stack(messages)
    output.square().mean().backward()
    return output.detach(), blocks.grad, partial.grad, module.query.grad


def check_parity(dtype):
    baseline, candidate = _run(dtype, False), _run(dtype, True)
    for expected, actual in zip(baseline, candidate, strict=True):
        assert torch.equal(expected, actual)


@gpu_test_main(exact_world_size=1, prefix="inkling2_loop_message_cache", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype in (torch.float32, torch.bfloat16):
        record_check(checks, f"message_cache_parity[{dtype}]", lambda: check_parity(dtype))
    return {"checks": checks}


if __name__ == "__main__":
    run()
