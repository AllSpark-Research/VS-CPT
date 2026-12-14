"""Opt-in plugin for the native Qwen3.5-9B step-C launcher (Swift 4.4.2)."""
import math
import os
import sys
from contextlib import ExitStack
from functools import partial, wraps
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plugin_native as native
from swift.loss_scale.other import IgnoreEmptyThinkLossScale
from visual_reading_route import OTHER, READING, UNANNOTATED, gate_tower_forward, paired_schedule


class VisualReadingTags(native.RoleBehaviorLossScale):
    def __init__(self, base_strategy='default'):
        IgnoreEmptyThinkLossScale.__init__(self, base_strategy)
        self.config = {'default_weight': OTHER, 'behavior': {'visual_reading': READING},
                       'combine': {'multi_behavior': 'max'}}

    def __call__(self, *args, **kwargs):
        contexts, scales = super().__call__(*args, **kwargs)
        if kwargs.get('rb_labels') is None:
            # Validation may be unannotated. Reject these markers during training.
            return contexts, [UNANNOTATED if w > 0 else 0 for w in scales]
        # A token straddling a visual/nonvisual boundary belongs to the LLM-only pass.
        return contexts, [READING if w == READING else OTHER if w > 0 else 0 for w in scales]


native.loss_scale_map['visual_reading_route'] = VisualReadingTags


def routed_optimizer_step(optimizer, step, visual_groups, has_visual):
    """Keep text CE out of the vision clip coefficient as well as out of its gradient."""
    from megatron.core.optimizer import optimizer as mcore_opt

    if not has_visual:
        # Keep the native step counter / scheduler, but block AdamW momentum and
        # decoupled decay from changing visual weights on an all-nonvisual step.
        with ExitStack() as stack:
            for group in visual_groups:
                saved_lr = group['lr']
                stack.callback(group.__setitem__, 'lr', saved_lr)
                group['lr'] = 0.
            return step()
    if optimizer.config.clip_grad <= 0:
        return step()

    leaves = getattr(optimizer, 'chained_optimizers', [optimizer])
    visual_ids = {id(p) for g in visual_groups for p in g['params']}
    native_prepare = optimizer.prepare_grads
    native_clip = mcore_opt.clip_grad_by_total_norm_fp32
    visual_norm = None

    def prepare():
        nonlocal visual_norm
        overflow = native_prepare()
        if not overflow:
            # The native norm handles DP shards, shared weights and TP replicas.
            # Every rank participates even if its local visual shard is empty.
            with ExitStack() as stack:
                for leaf in leaves:
                    params = [p for p in leaf.get_parameters() if id(p) in visual_ids]
                    stack.enter_context(patch.object(leaf, 'get_parameters', return_value=params))
                visual_norm = optimizer.get_grad_norm()
        return overflow

    def clip(parameters, max_norm, total_norm, use_decoupled_grad=False):
        vis, llm = [], []
        for param in parameters:
            (vis if id(param) in visual_ids else llm).append(param)
        if llm:
            native_clip(llm, max_norm, total_norm, use_decoupled_grad)
        if vis:
            native_clip(vis, max_norm, visual_norm, use_decoupled_grad)

    with patch.object(optimizer, 'prepare_grads', prepare), \
            patch.object(mcore_opt, 'clip_grad_by_total_norm_fp32', clip):
        return step()


def install():
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
    from mcore_bridge.model.mm_gpts.qwen3_5 import Qwen3_5Vit
    from swift.megatron.trainers import base
    from swift.megatron.trainers.trainer import MegatronTrainer

    if getattr(MegatronTrainer, '_visual_reading_route', False):
        return
    original_setup = MegatronTrainer.setup_model_training
    original_train = MegatronTrainer.train_step
    original_loss = MegatronTrainer.loss_func

    @wraps(original_setup)
    def setup(self):
        original_setup(self)
        args = self.args
        if (not args.calculate_per_token_loss or args.task_type != 'causal_lm'
                or args.virtual_pipeline_model_parallel_size or args.mtp_num_layers):
            raise ValueError('Routing requires per-token causal LM with no interleaved pipeline or MTP')
        if len(self.unwrapped_models) != 1:
            raise ValueError('Expected a single Qwen3.5 model chunk per stage')
        vision = self.unwrapped_models[0].visual
        if self.unwrapped_models[0].pre_process:
            if not isinstance(vision, Qwen3_5Vit) or not hasattr(vision.visual, 'merger'):
                raise ValueError('Expected Qwen3.5 visual tower with visual.merger')
            vision.visual.forward = gate_tower_forward(vision.visual.forward)
        # Swift 4.4.2 stores the scaled rate in max_lr; lr_mult is reset to 1.
        visual_lrs = (args.vit_lr, args.aligner_lr)
        if any(lr is None or math.isclose(lr, args.lr) for lr in visual_lrs):
            raise ValueError('Expected C recipe with dedicated visual learning-rate groups')
        self._reading_groups = [g for g in self.optimizer.param_groups
                                if any(math.isclose(g['max_lr'], lr) for lr in visual_lrs)]
        if self.unwrapped_models[0].pre_process and not self._reading_groups:
            raise RuntimeError('Visual optimizer groups not found')

    @wraps(original_train)
    def train(self, data_iterator):
        native_schedule = base.get_forward_backward_func()
        tracker = get_cuda_rng_tracker()

        def save_rng():
            return torch.get_rng_state(), torch.cuda.get_rng_state(), tracker.get_states()

        def restore_rng(states):
            cpu, cuda, parallel = states
            torch.set_rng_state(cpu)
            torch.cuda.set_rng_state(cuda)
            tracker.set_states(parallel)

        has_visual = None

        def record_count(count):
            nonlocal has_visual
            count = count.to(device=torch.cuda.current_device())
            dist.all_reduce(count, op=dist.ReduceOp.MAX)
            has_visual = bool(count.item())

        schedule = partial(paired_schedule, native_schedule, record_count=record_count,
                           save_rng=save_rng, restore_rng=restore_rng)
        optimizer_step = self.optimizer.step

        def step():
            if has_visual is None:
                raise RuntimeError('Missing visual token count')
            return routed_optimizer_step(self.optimizer, optimizer_step, self._reading_groups, has_visual)

        with patch.object(base, 'get_forward_backward_func', return_value=schedule), \
                patch.object(self.optimizer, 'step', step):
            return original_train(self, data_iterator)

    @wraps(original_loss)
    def loss(self, output_tensor, *, labels, loss_scale=None, **kwargs):
        # Training consumed tags before label shifting; validation uses all valid labels.
        return original_loss(self, output_tensor, labels=labels, loss_scale=None, **kwargs)

    MegatronTrainer.setup_model_training = setup
    MegatronTrainer.train_step = train
    MegatronTrainer.loss_func = loss
    MegatronTrainer._visual_reading_route = True


install()
