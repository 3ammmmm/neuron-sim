"""The cloth material parameters are frozen without the kernel toolchain, and the cloth topic loads without it."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cloth.core import cloth_step_state as state
from neuron_sim.cloth.core.cloth_batch_state import reference as cloth
from neuron_sim.cloth.core.cloth_step_entry import host
from neuron_sim.errors import OptionsError

ROOT = Path(__file__).resolve().parents[3]

_BLOCKED = '''
import sys


class Blocked:
    def find_spec(self, name, path=None, target=None):
        if name.partition('.')[0] == 'nki':
            raise ImportError('nki is blocked for this test')
        return None


sys.meta_path.insert(0, Blocked())
for name in list(sys.modules):
    if name.partition('.')[0] == 'nki':
        del sys.modules[name]

from neuron_sim.cloth import solver
from neuron_sim.cloth.core import step_cloth
from neuron_sim.cloth.core.cloth_step_entry import host, reference

assert step_cloth.extension is not None and solver.Options is not None and host.bind_material is not None
assert reference.BINDING.segment == 'cloth_step_entry'
assert not any(name.partition('.')[0] == 'nki' for name in sys.modules)
'''


def _model():
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    return state.bind(cloth.bind(points, np.zeros_like(points), np.array([[0, 1, 2]]), 1., 1., 3))


def test_cloth_topic_imports_without_nki():
    result = subprocess.run([sys.executable, '-B', '-c', _BLOCKED], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_bind_material_freezes_float32_parameters():
    model = _model()
    bound, parameters = host.bind_material(model, dt=.25, damping=.5)
    assert bound is model
    assert parameters['dt'] == np.float32(.25) and parameters['damping'] == np.float32(.5)
    assert all(value.dtype == np.float32 and not value.flags.writeable for value in parameters.values())
    with pytest.raises(TypeError):
        parameters['dt'] = 1


@pytest.mark.parametrize('bad, match', [(dict(damping=-1.), 'damping must be nonnegative'),
                                        (dict(wind=np.nan), 'wind must be finite in float32'),
                                        (dict(crease={'unknown': 1.}), 'unknown hinge_'),
                                        (dict(lame_lambda=-2., lame_mu=1.), 'lame_lambda must be at least -lame_mu')])
def test_bind_material_refuses_bad_parameters(bad, match):
    with pytest.raises(OptionsError, match=match):
        host.bind_material(_model(), **bad)


@pytest.mark.parametrize('bad, match', [
    # three nodes and one face: a wrong length would fail the first step for the whole batch
    (dict(damping=np.zeros(4)), r'cloth Options\.material: damping has shape \(4,\), expected .* broadcasts to \(3,\)'),
    (dict(dt=np.full(2, .01)), r'cloth Options\.material: dt has shape \(2,\)'),
    (dict(wind=np.zeros((2, 3))),
     r'cloth Options\.material: wind has shape \(2, 3\), expected .* broadcasts to \(1, 3\)'),
    (dict(density=np.zeros(2)), r'cloth Options\.material: density has shape \(2,\)'),
    (dict(dt='x'), "cloth Options\\.material: dt must be a real number or array, got 'x'"),
    (dict(damping=1e39), r'cloth Options\.material: damping must be finite in float32 .*got 1e\+39'),
    (dict(damping=-1.), r'cloth Options\.material: damping must be nonnegative, got -1\.0'),
    (dict(crease=5), r'cloth Options\.material: crease is a mapping'),
    (dict(seam=[('stiffness', 1.)]), r'cloth Options\.material: seam is a mapping'),
])
def test_bind_material_names_the_parameter_and_value(bad, match):
    """A bad material value raises OptionsError (also a ValueError) naming the field, the parameter and the value."""
    with pytest.raises(OptionsError, match=match):
        host.bind_material(_model(), **bad)


def test_bind_material_takes_per_node_and_per_face_values():
    _, parameters = host.bind_material(_model(), damping=np.zeros(3), wind=np.zeros((1, 3)), density=np.ones(1))
    assert parameters['damping'].shape == (3,) and parameters['wind'].shape == (1, 3)


@pytest.mark.simulator
def test_kernel_bind_wraps_the_host_pair():
    from neuron_sim.cloth.core.cloth_step_entry import kernel

    model = _model()
    bound = kernel.bind(model, dt=.25)
    expected = host.bind_material(model, dt=.25)
    assert bound.model[0] is expected[0]
    assert bound.model[1].keys() == expected[1].keys()
    for name, value in expected[1].items():
        np.testing.assert_array_equal(bound.model[1][name], value, err_msg=name)
