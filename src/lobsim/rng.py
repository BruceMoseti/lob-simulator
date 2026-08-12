"""Random streams.

Two implementations of the same scalar interface:

* `RandomStream(batched=False)` draws one value per call. This is the obvious first
  implementation and is kept as the benchmark reference.
* `RandomStream(batched=True)` draws `chunk` values at a time from NumPy and serves them one
  by one, which is roughly an order of magnitude cheaper per value.

They emit *identical sequences*. NumPy's Generator fills an array element by element from the
same bit stream, so `rng.random(n)` equals `n` calls to `rng.random()`. That holds only if a
stream is used for exactly one distribution, which is why each stream is fixed to a single
distribution at construction and why the exponential and normal streams are unit-scaled
(callers multiply by the scale they need). `tests/test_rng.py` pins this property.

Each simulation owns one `Streams` bundle whose members are spawned from a single seed, so a
run is fully determined by `(scenario parameters, seed)` and the streams stay independent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_CHUNK = 4096


class RandomStream:
    __slots__ = ("_rng", "_dist", "_chunk", "_buffer", "_index")

    def __init__(self, seed, dist: str, batched: bool = True, chunk: int = DEFAULT_CHUNK) -> None:
        self._rng = np.random.default_rng(seed)
        self._dist = dist
        self._chunk = chunk if batched else 0
        self._buffer = np.empty(0)
        self._index = 0

    def _draw(self, size):
        if self._dist == "uniform":
            return self._rng.random(size)
        if self._dist == "exponential":
            return self._rng.exponential(1.0, size)
        if self._dist == "normal":
            return self._rng.standard_normal(size)
        raise ValueError(f"unknown distribution {self._dist!r}")

    def next(self) -> float:
        if self._chunk == 0:
            return float(self._draw(None))
        index = self._index
        if index >= self._buffer.size:
            self._buffer = self._draw(self._chunk)
            index = 0
        self._index = index + 1
        return self._buffer[index]


@dataclass(slots=True)
class Streams:
    """One independent stream per source of randomness in a simulation."""

    interarrival: RandomStream
    event_type: RandomStream
    size: RandomStream
    offset: RandomStream
    cancel_pick: RandomStream
    price_noise: RandomStream

    @classmethod
    def from_seed(cls, seed: int, batched: bool = True) -> "Streams":
        children = np.random.SeedSequence(seed).spawn(6)
        return cls(
            interarrival=RandomStream(children[0], "exponential", batched),
            event_type=RandomStream(children[1], "uniform", batched),
            size=RandomStream(children[2], "uniform", batched),
            offset=RandomStream(children[3], "uniform", batched),
            cancel_pick=RandomStream(children[4], "uniform", batched),
            price_noise=RandomStream(children[5], "normal", batched),
        )
