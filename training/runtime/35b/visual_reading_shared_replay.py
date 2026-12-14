"""Two exact decoder VJPs sharing each layer's forward/recompute graph.

BF16, Qwen3.5 dense/MoE, TP/PP/CP=1, no dropout/quantization/offload only.
READING VJP requests input gradients only; the full VJP owns all LLM wgrads.
"""
from contextlib import ExitStack, contextmanager
from functools import wraps
from importlib import import_module
from unittest.mock import patch

import torch
from route_profile import phase


def protected_te_backward(backward, weight_flags):
    """TE normally consumes tensor_objects and clears saved norm statistics.

    Only used during autograd.grad(..., inputs=hidden_input). Restore Python
    context state and suppress fused main_grad writes for this first VJP.
    Tensor storage clearing is suppressed by the enclosing module-level patch.
    """
    @wraps(backward)
    def run(ctx, *grads):
        for key in ('fp8', 'cpu_offloading', 'debug', 'custom'):
            if getattr(ctx, key, False):
                raise RuntimeError(f'Shared visual replay does not support TE {key}')
        if getattr(ctx, 'fsdp_group', None) is not None:
            raise RuntimeError('Shared visual replay does not support TE FSDP')
        state = dict(ctx.__dict__)
        try:
            for key in weight_flags:
                if not hasattr(ctx, key):
                    raise RuntimeError(f'Unverified TE backward context: missing {key}')
                setattr(ctx, key, False)
            # LayerNormMLP reconnects main_grad even when its wgrad flags are
            # false, overwriting the existing buffers with None. Disable that
            # side effect for this input-only VJP; restore it for full backward.
            ctx.fuse_wgrad_accumulation = False
            return backward(ctx, *grads)
        finally:
            ctx.__dict__.clear()
            ctx.__dict__.update(state)
    return run


def protected_fuser_backward(backward):
    """Keep TE Ops' nested contexts intact for the subsequent full backward."""
    @wraps(backward)
    def run(ctx, *grads):
        allowed = {'BasicLinear', 'RMSNorm', 'SwiGLU', 'SiLU', 'GELU', 'GEGLU', 'Bias'}
        state = dict(ctx.__dict__)
        op_states = [(op_ctx, dict(op_ctx.__dict__)) for op_ctx in ctx.basic_op_ctxs]
        try:
            for op, op_ctx in zip(ctx.basic_ops, ctx.basic_op_ctxs):
                if type(op).__name__ not in allowed:
                    raise RuntimeError(f'Unverified shared TE operation: {type(op).__name__}')
                if getattr(op_ctx, 'with_quantized_compute', False):
                    raise RuntimeError('Shared TE Ops replay requires unquantized compute')
                if type(op).__name__ == 'BasicLinear':
                    if not hasattr(op_ctx, 'weight_requires_grad'):
                        raise RuntimeError('Unverified TE BasicLinear context')
                    op_ctx.weight_requires_grad = False
            # Both basic and fused backward kernels may clear saved storage.
            modules = {type(op).__module__ for op in ctx.basic_ops}
            modules.update(type(op).__module__ for op, _ in ctx.backward_ops)
            for op in list(ctx.basic_ops) + [op for op, _ in ctx.backward_ops]:
                for method in ('op_backward', 'fuser_backward'):
                    function = getattr(op, method, None)
                    if function is not None:
                        modules.add(function.__module__)
            with ExitStack() as stack:
                for name in modules:
                    module = import_module(name)
                    if hasattr(module, 'clear_tensor_data'):
                        stack.enter_context(patch.object(module, 'clear_tensor_data', lambda *args: None))
                return backward(ctx, *grads)
        finally:
            for op_ctx, op_state in op_states:
                op_ctx.__dict__.clear()
                op_ctx.__dict__.update(op_state)
            ctx.__dict__.clear()
            ctx.__dict__.update(state)
    return run


@contextmanager
def input_vjp_context():
    """Narrow, synchronous patch: parameter requires_grad flags never change.

    Called by one training thread/process. No concurrent backwards are supported.
    The normal full-loss backward immediately following it is entirely native.
    """
    specs = (
        ('linear', '_Linear', ('requires_wgrad',)),
        ('grouped_linear', '_GroupedLinear', ('weights_requires_grad',)),
        ('layernorm_linear', '_LayerNormLinear', ('requires_wgrad',)),
        ('layernorm_mlp', '_LayerNormMLP', ('fc1_weight_requires_grad', 'fc2_weight_requires_grad')),
    )
    with ExitStack() as stack:
        for module_name, class_name, flags in specs:
            module = import_module('transformer_engine.pytorch.module.' + module_name)
            cls = getattr(module, class_name)
            stack.enter_context(patch.object(cls, 'backward', staticmethod(protected_te_backward(cls.backward, flags))))
            stack.enter_context(patch.object(module, 'clear_tensor_data', lambda *tensors: None))
        fuser = import_module('transformer_engine.pytorch.ops.fuser')._OperationFuserAutogradFunction
        stack.enter_context(patch.object(fuser, 'backward', staticmethod(protected_fuser_backward(fuser.backward))))
        # Auxiliary router losses belong only to the full LLM backward.
        from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler
        stack.enter_context(patch.object(MoEAuxLossAutoScaler, 'backward',
            staticmethod(lambda ctx, grad: (grad, None))))
        yield


def _layer_kwargs(kwargs):
    out = dict(kwargs)
    for key in ('context', 'context_mask', 'attention_bias', 'inference_context'):
        if out.get(key) is not None:
            raise ValueError(f'Unsupported Qwen shared replay argument: {key}')
    if out.get('extract_layer_indices') or out.get('use_inner_quantization_context'):
        raise ValueError('Shared replay does not support feature extraction or quantization')
    out.pop('use_inner_quantization_context', None)
    out.pop('extract_layer_indices', None)
    out.pop('layer_offset', None)
    out['inference_context'] = None
    return out


class SharedRoutedDecoder(torch.autograd.Function):
    @staticmethod
    def forward(ctx, original_input, decoder, masks, kwargs, record):
        cfg = decoder.config
        if cfg.recompute_method == 'block':
            replay_layers = cfg.recompute_num_layers
        elif cfg.recompute_method == 'uniform' and cfg.recompute_num_layers == 1:
            replay_layers = len(decoder.layers)
        else:
            raise ValueError('Shared replay supports full/block/N or full/uniform/1')
        layer_kwargs = _layer_kwargs(kwargs)
        records = []
        hidden = original_input.detach()
        for i, layer in enumerate(decoder.layers):
            leaf = hidden.detach().requires_grad_()
            # Match native block checkpointing: retain the tail's graphs and
            # save only inputs for the checkpointed prefix of layers.
            with phase('decoder_forward', i), torch.set_grad_enabled(i >= replay_layers):
                hidden, context = decoder._layer_forward(layer, leaf, **layer_kwargs)
            if context is not None:
                raise RuntimeError('Expected decoder-only Qwen layers')
            records.append((leaf, hidden if i >= replay_layers else None))
        ctx.tape = decoder, masks, layer_kwargs, records
        if record is not None:
            record(dict(layers=len(records), replay_layers=min(replay_layers, len(records)),
                        tokens=original_input.shape[0], reading_tokens=int(masks.read.sum().item())))
        return hidden.detach()

    @staticmethod
    def backward(ctx, grad_output):
        decoder, masks, kwargs, records = ctx.tape
        full = grad_output
        visual = grad_output.masked_fill(~masks.read, 0)
        for i in range(len(records) - 1, -1, -1):
            leaf, output = records[i]
            if output is None:
                with phase('decoder_recompute', i), torch.enable_grad():
                    output, context = decoder._layer_forward(decoder.layers[i], leaf, **kwargs)
                if context is not None:
                    raise RuntimeError('Expected decoder-only Qwen layers')
            # No AccumulateGrad nodes for LLM parameters are executed by this
            # input-only VJP. TE's otherwise hidden main_grad side effects are
            # explicitly disabled by input_vjp_context.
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
        result = torch.where(masks.image.unsqueeze(-1), visual, full)
        ctx.tape = None
        return result, None, None, None, None


def routed_stack(forward, hidden_states, masks, parameters=None, record=None, **kwargs):
    if hidden_states.ndim != 3 or hidden_states.shape[:2] != masks.image.shape:
        raise RuntimeError('Qwen decoder must preserve [sequence, batch, hidden] token order')
    if not hidden_states.requires_grad:
        raise RuntimeError('Expected trainable visual and text embeddings')
    if not masks.has_image or not masks.has_other:
        return forward(hidden_states=hidden_states, **kwargs)
    if not masks.has_read:
        hidden_states.register_hook(lambda grad: grad.masked_fill(masks.image.unsqueeze(-1), 0))
        return forward(hidden_states=hidden_states, **kwargs)
    decoder = getattr(forward, '__self__', None)
    if decoder is None or not hasattr(decoder, '_layer_forward'):
        raise ValueError('Expected the native bound Qwen decoder checkpoint method')
    return SharedRoutedDecoder.apply(hidden_states, decoder, masks, kwargs, record)
