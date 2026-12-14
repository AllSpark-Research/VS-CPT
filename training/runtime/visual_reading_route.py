"""Route target-token CE in two sequential passes over the same packed contexts."""
from contextvars import ContextVar
from functools import wraps

import torch

# Stored in Swift's token-aligned loss_scale field until the training scheduler.
OTHER, READING, UNANNOTATED = 1, 2, 3
_stop_vision = ContextVar('stop_qwen_visual_gradient', default=False)


def gate_tower_forward(forward):
    @wraps(forward)
    def gated(*args, **kwargs):
        if _stop_vision.get():
            # The HF tower includes visual.merger. Text embedding/LM stay in autograd.
            with torch.no_grad():
                return forward(*args, **kwargs)
        return forward(*args, **kwargs)
    return gated


def split_targets(batch):
    labels = batch['labels']
    tags = batch.get('loss_scale')
    if tags is None or tags.shape != labels.shape:
        raise ValueError('Missing or misaligned visual_reading tags')
    valid = labels.ne(-100)
    if ((tags.ne(OTHER) & tags.ne(READING)) & valid).any().item():
        raise ValueError('Unannotated training row or invalid visual_reading tag')
    reading = tags.eq(READING)
    # Swift will shift each copy of labels exactly once in get_batch().
    common = {k: v for k, v in batch.items() if k not in ('labels', 'loss_scale')}
    other = dict(common, labels=labels.masked_fill(reading, -100))
    visual = dict(common, labels=labels.masked_fill(~reading, -100))
    return other, visual, (valid & reading).sum()


def paired_schedule(schedule, *, forward_step_func, num_microbatches, record_count,
                    save_rng, restore_rng, **kwargs):
    """Leave backward, DDP no_sync, loss scaling and GradBuffer handling to Megatron."""
    pending = None
    state = None
    total = None

    def forward(iterator, model, *args, **kw):
        nonlocal pending, state, total
        other_pass = pending is None
        if other_pass:
            part, pending, count = split_targets(next(iterator))
            total = count if total is None else total + count
            state = save_rng()
        else:
            part, pending = pending, None
            restore_rng(state)
            state = None
        token = _stop_vision.set(other_pass)
        try:
            return forward_step_func(iter((part,)), model, *args, **kw)
        finally:
            _stop_vision.reset(token)

    result = schedule(forward_step_func=forward, num_microbatches=2*num_microbatches, **kwargs)
    if pending is not None or total is None:
        raise RuntimeError('Incomplete visual_reading microbatch pair')
    record_count(total)
    return result
