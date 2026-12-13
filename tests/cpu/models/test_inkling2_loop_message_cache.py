"""Parity and cache lifetime for Inkling 2 Mini's loop-message preparation."""

import pytest
import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageAttentionResidual

from halo.models.families import inkling2


def _message_case(device, dtype, checkpointed, use_cache, requires):
    torch.manual_seed(731)
    config = Inkling2LoopTextConfig(hidden_size=64, num_hidden_layers=18, loop_layer_index_start=6, loop_layer_index_end=18)
    module = Inkling2LoopMessageAttentionResidual(config).to(device)
    torch.nn.init.normal_(module.query)
    blocks = torch.randn(1, 6, 4, 64, device=device, dtype=dtype, requires_grad=requires[0])
    partial = torch.randn(1, 6, 64, device=device, dtype=dtype, requires_grad=requires[1])
    state = torch.randn(1, 6, 64, device=device, requires_grad=True)
    weights = torch.randn(12, 64, 64, device=device, requires_grad=True)
    messages = []
    cache = {"entry": None}
    token = inkling2._LOOP_MESSAGE_CACHE.set(cache if use_cache else None)
    try:
        for index in range(12):
            message = inkling2._message_attention_residual_forward(module, blocks, partial, index)
            message.retain_grad()
            messages.append(message)

            def layer(hidden, value, weight):
                return hidden + torch.tanh((hidden + value.mean(dim=-2)) @ weight / 8)

            state = (
                checkpoint(layer, state, message, weights[index], use_reentrant=checkpointed == "reentrant")
                if checkpointed
                else layer(state, message, weights[index])
            )
    finally:
        inkling2._LOOP_MESSAGE_CACHE.reset(token)
    if use_cache:
        assert cache["entry"] is not None
    state.square().mean().backward()
    return state.detach(), blocks.grad, partial.grad, module.query.grad, weights.grad, *(m.grad for m in messages)


@pytest.mark.parametrize("checkpointed", [None, "reentrant", "nonreentrant"])
@pytest.mark.parametrize("requires", [(True, True), (False, True), (True, False), (False, False)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cached_messages_match_each_backward(dtype, requires, checkpointed):
    baseline = _message_case("cpu", dtype, checkpointed, False, requires)
    candidate = _message_case("cpu", dtype, checkpointed, True, requires)
    for expected, actual in zip(baseline, candidate, strict=True):
        assert (expected is None and actual is None) or torch.equal(expected, actual)


def test_cache_scope_resets_on_exception():
    outer = {"entry": None}
    token = inkling2._LOOP_MESSAGE_CACHE.set(outer)
    try:
        def raises(_self):
            assert inkling2._LOOP_MESSAGE_CACHE.get() is not outer
            raise ValueError("failure")

        with pytest.raises(ValueError, match="failure"):
            inkling2._loop_message_scope_forward(raises)(object())
        assert inkling2._LOOP_MESSAGE_CACHE.get() is outer
    finally:
        inkling2._LOOP_MESSAGE_CACHE.reset(token)


def test_cache_invalidates_when_inputs_or_epsilon_change():
    config = Inkling2LoopTextConfig(hidden_size=64, num_hidden_layers=18, loop_layer_index_start=6, loop_layer_index_end=18)
    module = Inkling2LoopMessageAttentionResidual(config)
    cache = {"entry": None}
    token = inkling2._LOOP_MESSAGE_CACHE.set(cache)
    try:
        blocks = torch.randn(1, 2, 3, 64)
        partial = torch.randn(1, 2, 64)
        with torch.no_grad():
            inkling2._message_attention_residual_forward(module, blocks, partial, 0)
            first = cache["entry"]
            inkling2._message_attention_residual_forward(module, blocks, partial, 1)
            assert cache["entry"] is first
            blocks.add_(1)
            inkling2._message_attention_residual_forward(module, blocks, partial, 0)
            second = cache["entry"]
            assert second is not first
            module.norm.eps *= 2
            inkling2._message_attention_residual_forward(module, blocks, partial, 0)
            assert cache["entry"] is not second
    finally:
        inkling2._LOOP_MESSAGE_CACHE.reset(token)


def test_forward_mode_autodiff_uses_eager_message_preparation():
    config = Inkling2LoopTextConfig(hidden_size=64, num_hidden_layers=18, loop_layer_index_start=6, loop_layer_index_end=18)
    module = Inkling2LoopMessageAttentionResidual(config)
    blocks = torch.randn(1, 2, 3, 64)
    partial = torch.randn(1, 2, 64)
    cache = {"entry": None}
    token = inkling2._LOOP_MESSAGE_CACHE.set(cache)
    try:
        def message(b, p):
            return inkling2._message_attention_residual_forward(module, b, p, 0)

        output, tangent = torch.func.jvp(message, (blocks, partial), (torch.ones_like(blocks), torch.ones_like(partial)))
        assert output.shape == tangent.shape and cache["entry"] is None
    finally:
        inkling2._LOOP_MESSAGE_CACHE.reset(token)


def test_inference_tensors_and_normalizer_hooks_preserve_behavior():
    config = Inkling2LoopTextConfig(hidden_size=64, num_hidden_layers=18, loop_layer_index_start=6, loop_layer_index_end=18)
    module = Inkling2LoopMessageAttentionResidual(config)
    cache = {"entry": None}
    token = inkling2._LOOP_MESSAGE_CACHE.set(cache)
    try:
        with torch.inference_mode():
            blocks = torch.randn(1, 2, 3, 64)
            partial = torch.randn(1, 2, 64)
            inkling2._message_attention_residual_forward(module, blocks, partial, 0)
        with torch.no_grad():
            inkling2._message_attention_residual_forward(module, blocks, partial, 0)
        assert cache["entry"] is None
        calls = []
        hook = module.norm.register_forward_hook(lambda *_: calls.append(1))
        try:
            blocks = torch.randn(1, 2, 3, 64, requires_grad=True)
            partial = torch.randn(1, 2, 64, requires_grad=True)
            sum(inkling2._message_attention_residual_forward(module, blocks, partial, i).sum() for i in range(3)).backward()
            assert len(calls) == 3 and cache["entry"] is None
        finally:
            hook.remove()
    finally:
        inkling2._LOOP_MESSAGE_CACHE.reset(token)


def test_trainable_normalizer_keeps_its_gradient():
    config = Inkling2LoopTextConfig(hidden_size=64, num_hidden_layers=18, loop_layer_index_start=6, loop_layer_index_end=18)
    module = Inkling2LoopMessageAttentionResidual(config)
    module.norm = torch.nn.RMSNorm(64)
    cache = {"entry": None}
    token = inkling2._LOOP_MESSAGE_CACHE.set(cache)
    try:
        blocks = torch.randn(1, 2, 3, 64, requires_grad=True)
        partial = torch.randn(1, 2, 64, requires_grad=True)
        inkling2._message_attention_residual_forward(module, blocks, partial, 0).sum().backward()
        assert module.norm.weight.grad is not None and cache["entry"] is None
    finally:
        inkling2._LOOP_MESSAGE_CACHE.reset(token)


def test_higher_order_gradients_remain_available():
    def run(use_cache):
        torch.manual_seed(21)
        config = Inkling2LoopTextConfig(hidden_size=64, num_hidden_layers=18, loop_layer_index_start=6, loop_layer_index_end=18)
        module = Inkling2LoopMessageAttentionResidual(config)
        torch.nn.init.normal_(module.query)
        blocks = torch.randn(1, 2, 3, 64, requires_grad=True)
        partial = torch.randn(1, 2, 64, requires_grad=True)
        token = inkling2._LOOP_MESSAGE_CACHE.set({"entry": None} if use_cache else None)
        try:
            loss = sum(inkling2._message_attention_residual_forward(module, blocks, partial, i).square().sum() for i in range(3))
        finally:
            inkling2._LOOP_MESSAGE_CACHE.reset(token)
        inputs = (blocks, partial, module.query)
        first = torch.autograd.grad(loss, inputs, create_graph=True)
        second = torch.autograd.grad(sum(grad.square().sum() for grad in first), inputs)
        return first, second

    baseline = run(False)
    candidate = run(True)
    for expected, actual in zip(baseline[0], candidate[0], strict=True):
        torch.testing.assert_close(expected, actual, rtol=1e-5, atol=1e-5)
    for expected, actual in zip(baseline[1], candidate[1], strict=True):
        torch.testing.assert_close(expected, actual, rtol=3e-5, atol=1e-4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
