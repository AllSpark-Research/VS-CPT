"""Single model forward, two loss masks, for Qwen3.5-35B with expert parallelism."""
import sys
import os
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
if os.getenv('VISUAL_ROUTE_RB_DIR'):
    sys.path.insert(0, os.environ['VISUAL_ROUTE_RB_DIR'])
# Reuse the existing tokenizer, dataset, optimizer groups, clipping and evaluation.
# Its paired train_step is replaced below, before constructing any trainer.
import plugin_visual_reading_route as legacy
from swift.megatron.trainers.trainer import MegatronTrainer
from visual_reading_route import OTHER, READING
sys.path.insert(0, str(Path(__file__).resolve().parent))
from visual_reading_shared_replay import routed_stack


class TargetMasks:
    """Swift has already shifted labels and tags; image input slots stay unshifted."""

    def __init__(self, batch, image_id, video_id):
        ids, labels, tags = batch['input_ids'], batch['labels'], batch.get('loss_scale')
        if ids.ndim != 2 or ids.shape != labels.shape or tags is None or tags.shape != labels.shape:
            raise ValueError('Expected aligned [batch, sequence] ids, labels and behavior tags')
        valid = labels.ne(-100)
        bad = valid & ~(tags.eq(READING) | tags.eq(OTHER))
        read = valid & tags.eq(READING)
        image = ids.eq(image_id) | ids.eq(video_id)
        invalid, self.has_read, self.has_other, self.has_image = torch.stack(
            [bad.any(), read.any(), (valid & ~read).any(), image.any()]).tolist()
        if invalid:
            raise ValueError('Missing or invalid visual_reading annotation on a supervised target')
        self.read = read.T.unsqueeze(-1)
        self.image = image.T
        # Every EP peer must run the same collectives, even if it has no image
        # or reading target locally. Zero masks preserve its exact objective.
        self.has_read = self.has_other = self.has_image = True


def install():
    if getattr(MegatronTrainer, '_visual_single_forward', False):
        return
    old_setup = MegatronTrainer.setup_model_training
    native_train = MegatronTrainer.train_step.__wrapped__

    @wraps(old_setup)
    def setup(self):
        old_setup(self)
        import fa4_adapter
        fa4_adapter.install()
        model = self.unwrapped_models[0]
        decoder = model.language_model.decoder
        c = decoder.config
        if ((c.tensor_model_parallel_size, c.pipeline_model_parallel_size, c.context_parallel_size) != (1, 1, 1)
                or c.sequence_parallel or c.fp8 or getattr(c, 'fp4', None)
                or c.distribute_saved_activations or getattr(c, 'enable_hyper_connections', False)
                or c.recompute_granularity != 'full'
                or not (c.recompute_method == 'block' and 0 <= c.recompute_num_layers <= len(decoder.layers)
                        or c.recompute_method == 'uniform' and c.recompute_num_layers == 1)
                or c.hidden_dropout != 0 or c.attention_dropout != 0
                or c.params_dtype != torch.bfloat16
                or getattr(c, 'cpu_offloading', False)):
            raise ValueError('Shared replay requires BF16 DP, zero dropout, TP/PP/CP=1, full/block/N or full/uniform/1')
        self._reading_decoder = decoder
        self._reading_params = tuple(p for p in decoder.layers.parameters() if p.requires_grad)
        cfg = model.visual.hf_config
        self._reading_ids = (cfg.image_token_id, cfg.video_token_id)

    @wraps(native_train)
    def train(self, data_iterator):
        decoder = self._reading_decoder
        stack = decoder._checkpointed_forward
        get_batch = self.get_batch
        optimizer_step = self.optimizer.step
        pending = None
        calls = 0
        has_read = False

        def batch(*args, **kwargs):
            nonlocal pending, has_read
            if pending is not None:
                raise RuntimeError('Previous microbatch did not enter the decoder')
            data = get_batch(*args, **kwargs)
            pending = TargetMasks(data, *self._reading_ids)
            has_read |= pending.has_read
            return data

        def forward(hidden_states, **kwargs):
            nonlocal pending, calls
            if pending is None:
                raise RuntimeError('Decoder called twice or reached without target masks')
            masks, pending = pending, None
            calls += 1
            return routed_stack(stack, hidden_states, masks, self._reading_params, **kwargs)

        def step():
            if pending is not None or calls != self.args.num_microbatches:
                raise RuntimeError(f'Expected one decoder forward per microbatch; observed {calls}')
            import fa4_adapter
            if fa4_adapter.CALLS == 0:
                raise RuntimeError('FA4 adapter was installed but never used')
            if dist.get_rank() == 0 and os.getenv('VISUAL_ROUTE_FA4_REAL_CHECK') == '1':
                if len(fa4_adapter.REAL_CHECKS) != 7:
                    raise RuntimeError('Real-activation FA4 forward/two-VJP validation did not finish')
            any_read = torch.tensor(int(has_read), device=self._reading_params[0].device)
            dist.all_reduce(any_read, op=dist.ReduceOp.MAX)
            return legacy.routed_optimizer_step(self.optimizer, optimizer_step, self._reading_groups,
                                                bool(any_read.item()))

        with patch.object(self, 'get_batch', batch), patch.object(decoder, '_checkpointed_forward', forward), \
                patch.object(self.optimizer, 'step', step):
            return native_train(self, data_iterator)

    MegatronTrainer.setup_model_training = setup
    MegatronTrainer.train_step = train
    MegatronTrainer._visual_single_forward = True


install()
