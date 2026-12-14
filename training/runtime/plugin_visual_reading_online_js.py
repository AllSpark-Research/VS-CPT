"""Current-model snow JS; full-text LLM CE and weighted ViT/merger gradients."""
import json
import math
import os
import sys
from bisect import bisect_right
from contextlib import contextmanager
from functools import partial, wraps
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

HERE = Path(__file__).resolve().parent
FAST = Path(os.environ['VISUAL_JS_FAST_RUNTIME'])
sys.path.insert(0, str(FAST))
import plugin_visual_reading_single_forward as fast
sys.path.insert(0, str(HERE))
from online_js_core import WeightedMasks, excluded_ranges, online_forward
from weight_core import spans_for_context, token_weights, group_tokens
from swift.template import ContextType
from swift.megatron.trainers.trainer import MegatronTrainer
from route_profile import phase
from deferred_metrics import DeferredLossMetrics
from megatron.core import mpu
from megatron.core.pipeline_parallel import schedules

from sparse_trace import SparseTraceWriter
from trace_hooks import SOURCE_ID, install_trace_hooks

TRACE_ENABLED = os.getenv('VISUAL_JS_TRACE', '1') == '1'
if TRACE_ENABLED:
    install_trace_hooks()

native = fast.legacy.native


class OnlineJSTags(fast.legacy.VisualReadingTags):
    def __call__(self, context_list, context_types, messages, **kwargs):
        payload = kwargs.get('rb_labels')
        if payload is None:
            return super().__call__(context_list, context_types, messages, **kwargs)
        if self.base_strategy != 'default':
            raise ValueError('Online JS requires default assistant-only supervision')
        metadata = json.loads(payload)
        if TRACE_ENABLED:
            SOURCE_ID.set(metadata['id'])
        tokenizer = native._TOKENIZER.get()
        if tokenizer is None or not tokenizer.is_fast:
            raise RuntimeError('Fast tokenizer offsets required')
        output, scales, index = [], [], 0
        for context, kind in zip(context_list, context_types):
            if kind != ContextType.RESPONSE:
                chunks, weights = self._inner_call(context, kind, None, None, None, True)
                output.extend(chunks); scales.extend(weights)
                continue
            for text in context if isinstance(context, list) else [context]:
                if not isinstance(text, str) or index >= len(metadata['contexts']):
                    raise ValueError('Unexpected supervised response context')
                meta = metadata['contexts'][index]
                spans = spans_for_context(text, meta, self.config)
                exclusions = excluded_ranges(text, meta)
                ends = [b for _, b in exclusions]
                encoded = tokenizer(text, return_attention_mask=False, add_special_tokens=False,
                                    return_offsets_mapping=True)
                weights = token_weights(text, encoded['offset_mapping'], spans, self.config)
                tags = []
                for (a, b), weight in zip(encoded['offset_mapping'], weights):
                    j = bisect_right(ends, a)
                    first = j < len(exclusions) and exclusions[j][0] < b
                    tags.append(2 if weight == 2 and not first else 1 if weight > 0 else 0)
                chunks, tags = group_tokens(encoded['input_ids'], tags)
                output.extend(chunks); scales.extend(tags)
                index += 1
        if index != len(metadata['contexts']):
            raise ValueError('Missing assistant contexts')
        return output, scales


native.loss_scale_map['visual_reading_online_js'] = OnlineJSTags


@contextmanager
def isolated_rng():
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
    tracker = get_cuda_rng_tracker()
    states = {key: value.clone() for key, value in tracker.get_states().items()}
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        try:
            yield
        finally:
            tracker.set_states(states)


def install():
    if getattr(MegatronTrainer, '_visual_online_js', False):
        return
    setup_before = MegatronTrainer.setup_model_training
    native_train = MegatronTrainer.train_step.__wrapped__
    native_fit = MegatronTrainer.train

    @wraps(setup_before)
    def setup(self):
        setup_before(self)
        model = self.unwrapped_models[0]
        self._js_settings = dict(threshold=float(os.getenv('VISUAL_JS_THRESHOLD', '0.001')),
                                temperature=float(os.getenv('VISUAL_JS_TEMPERATURE', '0.01')),
                                strength=float(os.getenv('VISUAL_JS_LAMBDA', '1')),
                                chunk=int(os.getenv('VISUAL_JS_CHUNK', '256')),
                                head_chunk=int(os.getenv('VISUAL_JS_HEAD_CHUNK', '1024')),
                                fused=os.getenv('VISUAL_JS_FUSED', '1') == '1')
        from online_js_core import js_weights
        js_weights(torch.zeros(1), **{k: v for k, v in self._js_settings.items() if k in ('threshold', 'temperature', 'strength')})
        if self.args.enable_channel_loss:
            raise ValueError('Deferred loss reporting requires channel metrics disabled')
        if self._js_settings['chunk'] < 1 or self.args.enable_dft_loss:
            raise ValueError('Positive JS chunk and ordinary CE required')
        processor = self.template.processor.image_processor
        if not processor.do_normalize or not processor.do_rescale or not math.isclose(processor.rescale_factor, 1 / 255):
            raise ValueError('Unsupported image preprocessing for RGB snow')
        self._js_pixels = dict(mean=processor.image_mean, std=processor.image_std)
        lm = model.language_model
        if not callable(getattr(lm, '_postprocess', None)) or not callable(getattr(lm, '_forward_output_layer', None)):
            raise ValueError('Expected mcore-bridge 1.6.0 output hooks')
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout) and module.p != 0:
                raise ValueError('Online image comparison requires zero dropout in every module')
        self._js_step = 0
        self._js_trace_writer = None
        print('[online-js] ' + json.dumps(dict(**self._js_settings, denominator='global valid target tokens',
              weight_normalization='none', control='RGB snow at processed resolution',
              sentence_mask='Unicode UAX29 first word of sentence/new line')), flush=True)

    @wraps(native_train)
    def train(self, data_iterator):
        model = self.unwrapped_models[0]
        records = []
        trace_capture_seconds = 0.
        logging_metrics = DeferredLossMetrics()
        optimizer_step = self.optimizer.step
        native_backward_step = schedules.backward_step

        def model_backward(*args, **kwargs):
            with phase('model_backward'):
                return native_backward_step(*args, **kwargs)

        def loss(*args, **kwargs):
            with phase('loss_func'):
                return logging_metrics.loss(*args, **kwargs)

        def forward(iterator, wrapped):
            nonlocal trace_capture_seconds
            data = self.get_batch(iterator, wrapped.module.module.vp_stage)
            with phase('prepare_masks'):
                masks = WeightedMasks(data, *self._reading_ids)
            data.pop('loss_scale')
            channels = data.pop('channel', None)
            output = online_forward(wrapped, model, data, masks, **self._js_pixels,
                                    **self._js_settings, rng_context=isolated_rng,
                                    noise_seed=(int(self.args.seed) + int(self.state.iteration) * 1000003
                                                + dist.get_rank() * 1009 + len(records)))
            if TRACE_ENABLED:
                if self._js_trace_writer is None:
                    root = os.getenv('VISUAL_JS_TRACE_DIR') or str(Path(self.args.output_dir) / 'visual_token_trace')
                    config = dict(world_size=dist.get_world_size(), dataset=self.args.dataset,
                                  model=self.args.model, trial=None,
                                  start_iteration=int(self.state.iteration), js=self._js_settings,
                                  tokenizer_template='Qwen3.5 / Swift4.4.2; shifted labels; CP=TP=PP=1')
                    self._js_trace_writer = SparseTraceWriter(root, dist.get_rank(), config)
                    print('[visual-trace] ' + str(self._js_trace_writer.path), flush=True)
                trace_capture_seconds += self._js_trace_writer.record(
                    int(self.state.iteration) + 1, len(records), data, masks,
                    getattr(self, '_js_trace_sources', None))
            records.append(masks.stats)
            return output, partial(loss, labels=data['labels'], loss_scale=None,
                                   channels=channels, packed_seq_params=data.get('packed_seq_params'))

        def step():
            with phase('logging_flush'):
                logging_metrics.flush(mpu.get_data_parallel_group(with_context_parallel=True),
                                      self.args.num_microbatches)
            if len(records) != self.args.num_microbatches:
                raise RuntimeError('Wrong number of original microbatch forwards')
            import fa4_adapter
            if fa4_adapter.CALLS == 0:
                raise RuntimeError('FA4 was not used')
            keys = ['valid', 'candidates', 'positive', 'weight_sum', 'js_sum', 'bad_forwards', 'original_forwards']
            stats = torch.tensor([sum(r[k] for r in records) for k in keys], dtype=torch.float64,
                                 device=self._reading_params[0].device)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            summary = dict(zip(keys, stats.tolist()))
            if dist.get_rank() == 0:
                print('[online-js-step] ' + json.dumps(dict(step=self._js_step, **summary)), flush=True)
            self._js_step += 1
            # Native Megatron owns the only global-token normalization.
            result = fast.legacy.routed_optimizer_step(self.optimizer, optimizer_step,
                                                      self._reading_groups, summary['positive'] > 0)
            if TRACE_ENABLED:
                step_number = int(self.state.iteration) + 1
                self._js_trace_writer.commit(step_number, len(records), result[0])
                if step_number == 1 or step_number % 5 == 0:
                    print('[visual-trace-step] ' + json.dumps(dict(step=step_number, rank=dist.get_rank(),
                        submitted_microbatches=len(records), capture_ms=trace_capture_seconds * 1000,
                        queued=self._js_trace_writer.queue.qsize())), flush=True)
            return result

        with patch.object(self, 'forward_step', forward), patch.object(self.optimizer, 'step', step), patch.object(schedules, 'backward_step', model_backward):
            return native_train(self, data_iterator)

    @wraps(native_fit)
    def fit(self, *args, **kwargs):
        try:
            return native_fit(self, *args, **kwargs)
        finally:
            writer = getattr(self, '_js_trace_writer', None)
            if writer is not None:
                writer.close()

    MegatronTrainer.train = fit
    MegatronTrainer.setup_model_training = setup
    MegatronTrainer.train_step = train
    MegatronTrainer._visual_online_js = True


install()
