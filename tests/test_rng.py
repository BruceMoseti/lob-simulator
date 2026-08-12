"""The optimized (batched) streams must be the same random numbers as the reference streams.

This is what makes the runtime benchmark a benchmark rather than a comparison of two different
simulators.
"""

import numpy as np
import pytest

from lobsim.rng import RandomStream, Streams


@pytest.mark.parametrize("dist", ["uniform", "exponential", "normal"])
def test_batched_stream_matches_scalar_stream(dist):
    scalar = RandomStream(7, dist, batched=False)
    batched = RandomStream(7, dist, batched=True, chunk=16)
    assert [scalar.next() for _ in range(100)] == [batched.next() for _ in range(100)]


def test_chunk_boundaries_do_not_shift_the_sequence():
    scalar = RandomStream(3, "uniform", batched=False)
    reference = [scalar.next() for _ in range(50)]
    for chunk in (1, 7, 50, 4096):
        stream = RandomStream(3, "uniform", batched=True, chunk=chunk)
        assert [stream.next() for _ in range(50)] == reference


def test_streams_are_independent_of_each_other():
    streams = Streams.from_seed(11)
    a = [streams.event_type.next() for _ in range(200)]
    b = [streams.size.next() for _ in range(200)]
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.2


def test_same_seed_reproduces_the_same_streams():
    first, second = Streams.from_seed(5), Streams.from_seed(5)
    assert first.price_noise.next() == second.price_noise.next()
    assert Streams.from_seed(5).price_noise.next() != Streams.from_seed(6).price_noise.next()


def test_exponential_stream_has_the_right_mean():
    stream = RandomStream(0, "exponential")
    draws = np.array([stream.next() for _ in range(50_000)])
    assert draws.mean() == pytest.approx(1.0, abs=0.02)
