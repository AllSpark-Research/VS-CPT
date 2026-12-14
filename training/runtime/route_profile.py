"""Optional CUDA event diagnostics; never enabled in production by default."""
import time
from collections import defaultdict
from contextlib import contextmanager

import torch


_active = None


def set_active(value):
    global _active
    _active = value


@contextmanager
def phase(name, layer=None):
    profiler = _active
    if profiler is None:
        yield
        return
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    before = torch.cuda.memory_allocated() if name == 'decoder_forward' else 0
    start.record()
    wall = time.perf_counter()
    try:
        yield
    finally:
        end.record()
        cpu_ms = 1000 * (time.perf_counter() - wall)
        allocation = torch.cuda.memory_allocated() - before if name == 'decoder_forward' else 0
        profiler.events.append((name, layer, start, end, cpu_ms, allocation))


class StepProfile:
    def __init__(self):
        self.events = []

    def finish(self):
        # The benchmark already synchronizes before calling this function.
        phases = defaultdict(lambda: dict(calls=0, cuda_ms=0., cpu_ms=0., allocation_bytes=0))
        layers = defaultdict(lambda: dict(calls=0, cuda_ms=0., cpu_ms=0., allocation_bytes=0))
        for name, layer, start, end, cpu_ms, allocation in self.events:
            cuda_ms = start.elapsed_time(end)
            targets = [phases[name]]
            if layer is not None:
                targets.append(layers[f'{name}.{layer}'])
            for target in targets:
                target['calls'] += 1
                target['cuda_ms'] += cuda_ms
                target['cpu_ms'] += cpu_ms
                target['allocation_bytes'] += allocation
        return dict(phases=dict(phases), layers=dict(layers))
