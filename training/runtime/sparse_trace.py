"""All-microbatch sparse weights: bounded background writer, no model tensors retained."""
import json
import queue
import struct
import threading
import time
import uuid
import zlib
from pathlib import Path

import numpy as np

MAGIC = b'VJS001\n'
HEADER = struct.Struct('<III')


class SparseTraceWriter:
    def __init__(self, root, rank, config, queue_size=16, shard_bytes=64 * 1024**2):
        self.path = Path(root) / f'rank-{rank:05d}' / f'session-{uuid.uuid4().hex}'
        self.path.mkdir(parents=True, exist_ok=False)
        self.rank = rank
        self.shard_bytes = shard_bytes
        self.queue = queue.Queue(maxsize=queue_size)
        self.error = None
        self.closed = False
        self.records = 0
        self.positive = 0
        self.bytes_written = 0
        self.write_seconds = 0.
        self.enqueue_seconds = 0.
        self.thread = threading.Thread(target=self._run, name='sparse-token-trace', daemon=True)
        (self.path / 'manifest.json').write_text(json.dumps(dict(
            format='VJS001', rank=rank, config=config, position_dtype='uint16', weight_dtype='float32',
            position_convention='zero-based shifted-loss/logit position; target input position = (position + 1) % sequence_length',
            omitted_positions='zero visual-gradient coefficient; not missing records',
            coverage='every training microbatch, including zero-positive microbatches',
            storage='zlib level 1; no text, images, logits, activations or gradients',
            commits='step records describe completed optimizer calls; abrupt termination may leave an uncommitted tail',
        ), ensure_ascii=False, indent=2) + '\n')
        self.thread.start()

    def check(self):
        if self.error is not None:
            raise RuntimeError(f'Sparse trace write failed (no silent dropping): {self.path}') from self.error

    def _put(self, item):
        self.check()
        if self.closed:
            raise RuntimeError('Sparse trace writer already closed')
        while True:
            self.check()
            try:
                self.queue.put(item, timeout=.1)
                return
            except queue.Full:
                # Backpressure is deliberate: full coverage must never silently drop a batch.
                continue

    def enqueue(self, metadata, pairs):
        started = time.perf_counter()
        if pairs.dtype != np.float32 or pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError('Expected owned CPU float32 [N, position/weight] array')
        self._put((dict(metadata, kind='microbatch', rank=self.rank), pairs))
        self.enqueue_seconds += time.perf_counter() - started

    def record(self, step, microbatch, data, masks, sources):
        import torch
        started = time.perf_counter()
        if masks.weight.shape[1:] != (1, 1) or masks.weight.shape[0] > 65536:
            raise ValueError('Sparse trace is validated for MBS1 and <=65536 positions')
        if not sources or any(x is None for x in sources):
            raise ValueError('Missing packed sample references; refusing unlocatable trace')
        packed = data['packed_seq_params']
        cu = packed.cu_seqlens_q.detach().cpu().tolist()
        lengths = packed.seq_lens.detach().cpu().tolist()
        if len(lengths) != len(sources) or len(cu) < len(sources) + 1:
            raise ValueError('Packed sequence/sample-reference count mismatch')
        if any(int(n) != ref['encoded_length'] for n, ref in zip(lengths, sources)):
            raise ValueError('Packed lengths differ from recorded encoded samples')
        flat = masks.weight[:, 0, 0].detach()
        positions = (flat > 0).nonzero(as_tuple=False).flatten()
        # One small D2H transfer. float32 represents every position <=65535 exactly.
        pairs = torch.stack((positions.float(), flat.index_select(0, positions)), dim=1).cpu().numpy()
        metadata = dict(step=int(step), microbatch=int(microbatch), sequence_length=int(flat.numel()),
                        cu_seqlens=cu, real_seq_lens=lengths, samples=sources,
                        supervised_tokens=int(masks.stats['valid']),
                        candidate_tokens=int(masks.stats['candidates']))
        self.enqueue(metadata, pairs)
        return time.perf_counter() - started

    def commit(self, step, microbatches, updated):
        self._put((dict(kind='step', rank=self.rank, step=int(step), microbatches=int(microbatches),
                       optimizer_updated=bool(updated)), None))

    def _run(self):
        part = None
        index = None
        part_number = -1
        try:
            index = (self.path / 'index.jsonl').open('x', buffering=65536)
            while True:
                item = self.queue.get()
                if item is None:
                    break
                started = time.perf_counter()
                metadata, pairs = item
                if metadata['kind'] == 'step':
                    if part is not None:
                        part.flush()
                    index.write(json.dumps(metadata, separators=(',', ':')) + '\n')
                    index.flush()
                else:
                    positions, weights = pairs[:, 0], pairs[:, 1]
                    if (not np.isfinite(weights).all() or (weights <= 0).any()
                            or (positions < 0).any() or (positions >= metadata['sequence_length']).any()
                            or not np.array_equal(positions, positions.astype(np.uint16))
                            or (np.diff(positions) <= 0).any()):
                        raise ValueError('Invalid sparse positions/weights')
                    metadata['nonzero_tokens'] = len(pairs)
                    encoded_meta = json.dumps(metadata, ensure_ascii=False, separators=(',', ':')).encode()
                    raw = positions.astype('<u2').tobytes() + weights.astype('<f4').tobytes()
                    payload = zlib.compress(raw, level=1)
                    frame = HEADER.pack(len(encoded_meta), len(payload), zlib.crc32(payload)) + encoded_meta + payload
                    if part is None or part.tell() + len(frame) > self.shard_bytes:
                        if part is not None:
                            part.close()
                        part_number += 1
                        part = (self.path / f'part-{part_number:05d}.bin').open('xb', buffering=262144)
                        part.write(MAGIC)
                    offset = part.tell()
                    part.write(frame)
                    part.flush()
                    index.write(json.dumps(dict(kind='microbatch', step=metadata['step'],
                        microbatch=metadata['microbatch'], file=Path(part.name).name, offset=offset,
                        nonzero_tokens=len(pairs)), separators=(',', ':')) + '\n')
                    index.flush()
                    self.records += 1
                    self.positive += len(pairs)
                    self.bytes_written += len(frame)
                self.write_seconds += time.perf_counter() - started
        except BaseException as error:
            self.error = error
        finally:
            if part is not None:
                part.close()
            if index is not None:
                index.close()

    def close(self):
        if self.closed:
            self.check()
            return
        self._put(None)
        self.closed = True
        self.thread.join(timeout=60)
        self.check()
        if self.thread.is_alive():
            raise RuntimeError('Sparse trace did not drain within 60 seconds')


def read_record(path, offset):
    with Path(path).open('rb') as stream:
        if stream.read(len(MAGIC)) != MAGIC:
            raise ValueError('Unknown sparse trace format')
        stream.seek(offset)
        size_meta, size_payload, checksum = HEADER.unpack(stream.read(HEADER.size))
        metadata = json.loads(stream.read(size_meta))
        payload = stream.read(size_payload)
    if len(payload) != size_payload or zlib.crc32(payload) != checksum:
        raise ValueError('Incomplete/corrupt sparse trace frame')
    raw = zlib.decompress(payload)
    count = metadata['nonzero_tokens']
    if len(raw) != count * 6:
        raise ValueError('Invalid sparse payload size')
    return metadata, np.frombuffer(raw, dtype='<u2', count=count), np.frombuffer(raw, dtype='<f4', offset=2*count)
