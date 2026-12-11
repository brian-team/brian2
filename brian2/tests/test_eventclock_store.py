"""Regression tests for snapshots of networks with scheduled operations."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from brian2 import Network, NeuronGroup, ms, prefs


@pytest.mark.parametrize("target", ["numpy", "cython"])
@pytest.mark.parametrize("to_file", [False, True])
@pytest.mark.parametrize("snapshot_time", [0, 0.5, 0.75, 2])
def test_eventclock_store_restore(tmp_path, to_file, snapshot_time, target):
    """Restoring must neither replay past events nor lose future events."""
    prefs.codegen.target = target
    group = NeuronGroup(1, "v : 1")
    operation = group.run_at("v += 1", times=[0.5, 1, 1.5] * ms)
    network = Network(group)
    if snapshot_time:
        network.run(snapshot_time * ms)
    value = group.v[:].copy()
    filename = str(tmp_path / "snapshot.pkl") if to_file else None
    network.store(filename=filename)
    state = operation.clock._full_state()
    network.run((2.5 - snapshot_time) * ms)
    expected = group.v[:].copy()
    assert_array_equal(expected, [3])

    for _ in range(2):
        network.restore(filename=filename)
        assert_array_equal(group.v[:], value)
        assert float(network.t / ms) == snapshot_time
        for name, (values, _) in state.items():
            assert_array_equal(operation.clock.variables[name].get_value(), values)
        network.run((2.5 - snapshot_time) * ms)
        assert_array_equal(group.v[:], expected)


def test_empty_eventclock_store_restore():
    """An exhausted/empty event schedule can still be saved and restored."""
    prefs.codegen.target = "numpy"
    group = NeuronGroup(1, "v : 1")
    group.run_at("v += 1", times=np.array([]) * ms)
    network = Network(group)
    network.store()
    network.run(ms)
    network.restore()
    network.run(ms)
    assert_array_equal(group.v[:], [0])
