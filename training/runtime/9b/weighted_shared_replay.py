"""Continuous visual weights on the previously verified shared-replay implementation."""
import torch
from route_profile import phase
from visual_reading_shared_replay import SharedRoutedDecoder, input_vjp_context


class WeightedRoutedDecoder(torch.autograd.Function):
    forward = staticmethod(SharedRoutedDecoder.forward)

    @staticmethod
    def backward(ctx, grad_output):
        with phase('decoder_backward'):
            return WeightedRoutedDecoder._backward_impl(ctx, grad_output)

    @staticmethod
    def _backward_impl(ctx, grad_output):
        decoder, masks, kwargs, records = ctx.tape
        full = grad_output
        visual = (grad_output * masks.weight).to(grad_output.dtype) if masks.has_weight else None
        for i in range(len(records) - 1, -1, -1):
            leaf, output = records[i]
            if output is None:
                with phase('decoder_recompute', i), torch.enable_grad():
                    output, context = decoder._layer_forward(decoder.layers[i], leaf, **kwargs)
                if context is not None:
                    raise RuntimeError('Expected decoder-only Qwen layers')
            if visual is not None:
                with phase('reading_vjp', i), input_vjp_context():
                    visual, = torch.autograd.grad(output, leaf, visual, retain_graph=True)
            with phase('llm_vjp', i):
                torch.autograd.backward(output, full)
            full = leaf.grad
            if full is None:
                raise RuntimeError('Missing full-loss decoder input gradient')
            leaf.grad = None
            records[i] = None
            del output, leaf
        if visual is None:
            result = full.masked_fill(masks.image.unsqueeze(-1), 0)
        else:
            result = torch.where(masks.image.unsqueeze(-1), visual, full)
        ctx.tape = None
        return result, None, None, None, None


def routed_stack(forward, hidden_states, masks, **kwargs):
    if hidden_states.ndim != 3 or hidden_states.shape[:2] != masks.image.shape:
        raise RuntimeError('Expected matching [sequence, batch, hidden] inputs')
    if not hidden_states.requires_grad:
        raise RuntimeError('Expected trainable input embeddings')
    if not masks.has_image:
        return forward(hidden_states=hidden_states, **kwargs)
    if not masks.has_read:
        hidden_states.register_hook(lambda grad: grad.masked_fill(masks.image.unsqueeze(-1), 0))
        return forward(hidden_states=hidden_states, **kwargs)
    decoder = getattr(forward, '__self__', None)
    if decoder is None or not hasattr(decoder, '_layer_forward'):
        raise ValueError('Expected bound Qwen decoder checkpoint method')
    # Even an all-reading batch needs routing: fractional weights are not 1.
    return WeightedRoutedDecoder.apply(hidden_states, decoder, masks, kwargs, None)
