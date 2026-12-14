"""FA4 for the verified BF16, dropout-free, TP/CP=1 packed Qwen attention.

Only replace TE's public varlen FA2 call. Leave TE's masks, layouts, scale,
projections, DDP hooks, and both routed decoder VJPs unchanged.
"""
import json
import os
from pathlib import Path
from importlib.metadata import version

import torch
from flash_attn.flash_attn_interface import flash_attn_varlen_func as fa2
from flash_attn.cute import flash_attn_varlen_func as fa4

CALLS = 0
REAL_CHECKS = []
_checking = False
_installed = False


def compare(actual, reference, name, limit=0.02):
    a, b = actual.detach().float(), reference.detach().float()
    assert torch.isfinite(a).all() and torch.isfinite(b).all(), name
    norm = b.norm().clamp_min(1e-20)
    relative = float((a - b).norm() / norm)
    cosine = float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))
    if float(b.norm()) == 0:
        assert torch.count_nonzero(a) == 0, name
        cosine = 1.0
    assert relative < limit and cosine > 0.999, (name, relative, cosine)
    return dict(name=name, relative_l2=relative, cosine=cosine)


def call_fa4(q, k, v, cq, ck, mq, mk, *, softmax_scale=None, causal=True,
             window_size=(-1, -1), deterministic=False):
    window = tuple(None if x == -1 else x for x in window_size)
    out, _ = fa4(q, k, v, cu_seqlens_q=cq, cu_seqlens_k=ck,
               max_seqlen_q=mq, max_seqlen_k=mk, softmax_scale=softmax_scale,
               causal=causal, window_size=window, deterministic=deterministic)
    return out


def checked_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                   dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1),
                   softcap=0.0, alibi_slopes=None, deterministic=False, return_attn_probs=False,
                   block_table=None, **kwargs):
    global CALLS, _checking
    if (dropout_p != 0 or softcap != 0 or alibi_slopes is not None
            or return_attn_probs or block_table is not None or kwargs
            or not causal or window_size not in ((-1, -1), (-1, 0))):
        raise ValueError('FA4 adapter only supports verified packed causal attention without dropout/bias')
    if (q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype
            or q.ndim != 3 or q.shape[1:] != (16, 256)
            or k.shape[1:] != (2, 256) or v.shape != k.shape):
        raise ValueError(f'Unverified attention shapes: {q.shape}, {k.shape}, {v.shape}, {q.dtype}')
    options = dict(softmax_scale=softmax_scale, causal=causal,
                   window_size=window_size, deterministic=deterministic)
    out = call_fa4(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, **options)
    CALLS += 1
    # Verify real model activations, and both actual upstream gradients, once.
    # This runs only on rank zero during warmup; no parameter gradients are touched.
    if (os.getenv('VISUAL_ROUTE_FA4_REAL_CHECK') == '1' and os.getenv('RANK', '0') == '0'
            and not _checking and out.requires_grad and q.shape[0] >= 4096):
        _checking = True
        inputs = tuple(t.detach() for t in (q, k, v))
        with torch.no_grad():
            reference = fa2(*inputs, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                            dropout_p=0.0, **options)
            REAL_CHECKS.append(compare(out, reference, 'real_forward'))
        del reference
        count = 0

        def verify(gradient):
            nonlocal count
            if count >= 2:
                raise RuntimeError('Unexpected third VJP through the checked attention graph')
            with torch.enable_grad():
                leaves = tuple(t.detach().requires_grad_() for t in inputs)
                ref = fa2(*leaves, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                          dropout_p=0.0, **options)
                expected = torch.autograd.grad(ref, leaves, gradient)
                candidate = call_fa4(*leaves, cu_seqlens_q, cu_seqlens_k,
                                     max_seqlen_q, max_seqlen_k, **options)
                actual = torch.autograd.grad(candidate, leaves, gradient)
            for name, a, b in zip(('dq', 'dk', 'dv'), actual, expected):
                REAL_CHECKS.append(compare(a, b, f'real_vjp{count}.{name}'))
            count += 1
            if count == 2:
                path = Path(os.environ['VISUAL_ROUTE_BENCH_RESULTS']).with_suffix('.fa4_real.json')
                path.write_text(json.dumps(dict(passed=True, checks=REAL_CHECKS), indent=2))
                print('[fa4-real] PASS: real forward and both upstream VJPs', flush=True)
            return gradient

        out.register_hook(verify)
    return out


def install():
    global _installed
    if _installed:
        return
    assert version('flash-attn-4') == '4.0.0b41'
    assert torch.cuda.get_device_capability()[0] == 10
    from transformer_engine.pytorch.attention.dot_product_attention import backends
    if backends.flash_attn_varlen_func is not fa2:
        raise RuntimeError('Unexpected TE varlen function; cannot safely replace attention')
    backends.flash_attn_varlen_func = checked_varlen
    _installed = True
    print('[fa4] installed packed BF16 Qwen adapter; vision attention unchanged', flush=True)
