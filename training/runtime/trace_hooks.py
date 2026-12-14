"""Carry only source IDs, lengths and checksums through the existing packing pipeline."""
import contextvars
import hashlib
from functools import wraps

import numpy as np

SOURCE_ID = contextvars.ContextVar('visual_trace_source_id', default=None)
KEY = '_visual_sparse_trace_sources'


def install_trace_hooks():
    from swift.template import Template
    from swift.megatron.trainers.base import BaseMegatronTrainer
    if getattr(Template, '_visual_sparse_trace_hooks', False):
        return
    native_encode = Template.encode
    native_collator = Template.data_collator
    native_prepare = BaseMegatronTrainer._prepare_batch

    @wraps(native_encode)
    def encode(self, *args, **kwargs):
        handle = SOURCE_ID.set(None)
        try:
            result = native_encode(self, *args, **kwargs)
            source = SOURCE_ID.get()
            rows = result if isinstance(result, (list, tuple)) else [result]
            for part, row in enumerate(rows):
                ids = np.asarray(row['input_ids'], dtype='<i4')
                row[KEY] = None if source is None else dict(source_id=str(source), part=part,
                    encoded_length=len(ids), input_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest())
            return result
        finally:
            SOURCE_ID.reset(handle)

    @wraps(native_collator)
    def collator(self, batch, *args, **kwargs):
        rows = sum(batch, start=[]) if self.packing and isinstance(batch[0], list) else batch
        references = [row.pop(KEY, None) for row in rows]
        result = native_collator(self, batch, *args, **kwargs)
        result[KEY] = references
        return result

    @wraps(native_prepare)
    def prepare(self, data, *args, **kwargs):
        references = data.pop(KEY, None)
        result = native_prepare(self, data, *args, **kwargs)
        self._js_trace_sources = references
        return result

    Template.encode = encode
    Template.data_collator = collator
    BaseMegatronTrainer._prepare_batch = prepare
    Template._visual_sparse_trace_hooks = True
