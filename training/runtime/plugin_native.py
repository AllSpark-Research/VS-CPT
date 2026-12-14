"""ms-swift 4.4.2 external plugin; never edits the installed package."""
import contextvars
import functools
import json
import os
import sys
from pathlib import Path

import yaml
import swift
if swift.__version__ != '4.4.2':
    raise RuntimeError('role_behavior plugin is validated for ms-swift 4.4.2 only')
from swift.dataset import DatasetMeta, register_dataset
from swift.dataset.preprocessor import RowPreprocessor
from swift.loss_scale.mapping import loss_scale_map
from swift.loss_scale.other import IgnoreEmptyThinkLossScale
from swift.template import ContextType, Template

sys.path.insert(0, str(Path(__file__).resolve().parent))
from weight_core import normalize_row, validate_config, spans_for_context, token_weights, group_tokens

if not hasattr(Template, '_role_behavior_tokenizer_context'):
    Template._role_behavior_tokenizer_context = contextvars.ContextVar('role_behavior_tokenizer', default=None)
_TOKENIZER = Template._role_behavior_tokenizer_context

class RoleBehaviorLossScale(IgnoreEmptyThinkLossScale):
    is_binary = False

    def __init__(self, base_strategy='default'):
        super().__init__(base_strategy)
        with open(os.environ['ROLE_BEHAVIOR_CONFIG']) as stream:
            self.config = validate_config(yaml.safe_load(stream))

    def __call__(self, context_list, context_types, messages, **kwargs):
        payload = kwargs.get('rb_labels')
        if payload is None:
            # Existing, unlabelled validation data keeps ignore_empty_think behavior.
            return super().__call__(context_list, context_types, messages, **kwargs)
        if self.base_strategy not in ('default', 'all'):
            raise ValueError('role_behavior supports default/all strategies')
        metadata = json.loads(payload)
        tokenizer = _TOKENIZER.get()
        if tokenizer is None or not tokenizer.is_fast:
            raise RuntimeError('A fast tokenizer with offsets is required')
        output, scales, response_index = [], [], 0
        for context, kind in zip(context_list, context_types):
            if kind != ContextType.RESPONSE:
                new_context, new_scale = self._inner_call(context, kind, None, None, None, True)
                output.extend(new_context); scales.extend(new_scale)
                continue
            chunks = context if isinstance(context, list) else [context]
            for text in chunks:
                if not isinstance(text, str):
                    raise ValueError('Weighted response must be text')
                if response_index >= len(metadata['contexts']):
                    raise ValueError('Extra assistant context')
                meta = metadata['contexts'][response_index]
                spans = spans_for_context(text, meta, self.config)
                encoded = tokenizer(text, return_attention_mask=False, add_special_tokens=False,
                                    return_offsets_mapping=True)
                weights = token_weights(text, encoded['offset_mapping'], spans, self.config)
                tokens, token_scales = group_tokens(encoded['input_ids'], weights)
                output.extend(tokens); scales.extend(token_scales)
                response_index += 1
        if response_index != len(metadata['contexts']):
            raise ValueError(f'Missing assistant contexts for {metadata["id"]}')
        return output, scales

if not getattr(Template._swift_encode, '_role_behavior_wrapped', False):
    original_encode = Template._swift_encode

    @functools.wraps(original_encode)
    def encode_with_tokenizer(self, inputs):
        token = _TOKENIZER.set(self.tokenizer)
        try:
            return original_encode(self, inputs)
        finally:
            _TOKENIZER.reset(token)

    encode_with_tokenizer._role_behavior_wrapped = True
    Template._swift_encode = encode_with_tokenizer

loss_scale_map['role_behavior'] = RoleBehaviorLossScale
if 'rb_labels' not in RowPreprocessor.standard_keys:
    RowPreprocessor.standard_keys.append('rb_labels')

class RoleBehaviorPreprocessor(RowPreprocessor):
    """Native Swift preprocessing hook; token weighting is unchanged."""

    def preprocess(self, row):
        return normalize_row(row)


for variable in ('VISUAL_READING_TRAIN_DATA', 'VISUAL_READING_VAL_DATA'):
    register_dataset(DatasetMeta(dataset_path=os.environ[variable],
                                 preprocess_func=RoleBehaviorPreprocessor()), exist_ok=True)
