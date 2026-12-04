"""Additive metrics and synchronized per-module latency measurements."""

from collections import defaultdict
from contextlib import contextmanager
import json
from time import perf_counter

import numpy as np
import torch as th
import torch.distributed as dist


class Metrics:
    def __init__(self):
        self.values = defaultdict(lambda: [0.0, 0.0])

    def add(self, key, numerator, denominator=0):
        self.values[key][0] += float(numerator)
        self.values[key][1] += float(denominator)

    def merge(self, other):
        for key, (numerator, denominator) in other.values.items():
            self.add(key, numerator, denominator)

    def reduce(self, device):
        if not dist.is_initialized():
            return self
        key_lists = [None] * dist.get_world_size()
        dist.all_gather_object(key_lists, sorted(self.values))
        keys = sorted({key for group in key_lists for key in group})
        packed = th.tensor([self.values[key] for key in keys], dtype=th.float64, device=device)
        dist.all_reduce(packed)
        self.values.update(zip(keys, packed.tolist()))
        return self

    def scalars(self):
        return {key: numerator / denominator if denominator else numerator
                for key, (numerator, denominator) in self.values.items() if np.isfinite(numerator)}

    def log(self, logger, prefix, step):
        for key, value in sorted(self.scalars().items()):
            logger.log_stat(f"{prefix}/{key}", value, step)


class Latency:
    def __init__(self, device):
        self.device = device
        self.samples = defaultdict(list)
        self.bucket = None

    def add(self, name, value):
        self.samples[name].append(value)
        if self.bucket is not None:
            self.samples[f"{self.bucket}/{name}"].append(value)

    @contextmanager
    def measure(self, name, cuda=False):
        if cuda and self.device.type == "cuda":
            th.cuda.synchronize(self.device)
        start = perf_counter()
        try:
            yield
        finally:
            if cuda and self.device.type == "cuda":
                th.cuda.synchronize(self.device)
            self.add(name, (perf_counter() - start) * 1000)

    def summary(self):
        return {name: {"count": len(samples), "median_ms": float(np.median(samples)),
                       "p95_ms": float(np.percentile(samples, 95))}
                for name, samples in self.samples.items()}


def append_json(path, row):
    with path.open("a") as stream:
        stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")


class UpdateProfile:
    def __init__(self, device):
        self.device = device
        self.cuda = device.type == "cuda"
        self.peak_allocated = 0
        self.peak_reserved = 0
        self.modules = {}
        self.sync()
        self.start = perf_counter()
        self.reset_peak()

    def sync(self):
        if self.cuda:
            th.cuda.synchronize(self.device)

    def reset_peak(self):
        if self.cuda:
            th.cuda.reset_peak_memory_stats(self.device)

    def read_peak(self):
        if not self.cuda:
            return 0
        allocated = th.cuda.max_memory_allocated(self.device)
        self.peak_allocated = max(self.peak_allocated, allocated)
        self.peak_reserved = max(self.peak_reserved, th.cuda.max_memory_reserved(self.device))
        return allocated

    @contextmanager
    def measure(self, name):
        self.sync()
        self.read_peak()
        baseline = th.cuda.memory_allocated(self.device) if self.cuda else 0
        self.reset_peak()
        start = perf_counter()
        try:
            yield
        finally:
            self.sync()
            self.modules[name] = {
                "forward_ms": (perf_counter() - start) * 1000,
                "forward_extra_allocated_bytes": self.read_peak() - baseline,
            }

    def finish(self):
        self.sync()
        self.read_peak()
        return dict(update_ms=(perf_counter() - self.start) * 1000,
                    peak_allocated_bytes=self.peak_allocated if self.cuda else None,
                    peak_reserved_bytes=self.peak_reserved if self.cuda else None,
                    module_sample=self.modules)
