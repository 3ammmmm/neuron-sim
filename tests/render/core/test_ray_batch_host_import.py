"""The host routing modules of the dense ray segment import without the NKI package."""

import importlib
import sys

import pytest

MODULES = ('neuron_sim.render.core.ray_batch_bindings', 'neuron_sim.render.core.render_resident_batches')


@pytest.mark.parametrize('name', MODULES)
def test_imports_without_nki(monkeypatch, name):
    for blocked in ('nki', 'nki.isa', 'nki.language'):
        monkeypatch.setitem(sys.modules, blocked, None)
    for loaded in (*MODULES, 'neuron_sim.render.core.ray.kernel'):
        monkeypatch.delitem(sys.modules, loaded, raising=False)
    module = importlib.import_module(name)
    assert module.OPERATOR.status == 'reference'
    assert 'neuron_sim.render.core.ray.kernel' not in sys.modules
