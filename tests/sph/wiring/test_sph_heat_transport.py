"""The ``after`` term ``sph_heat_transport`` against the operator on the frame the step left."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from neuron_sim.sph.wiring._frame import frame
from tests.runtime.test_step_extension_behaviour import XML

CONFIG = ns.sph.Config(4, 6, origin=(-.125,) * 3, cell_size=.25, viscosity=.03125)


def _state(nenv=2):
    data = ns.sph.state(CONFIG, nenv)
    data.pos[..., 0] = [0., .125, .25, .5]
    data.pos[1, :, 1] = .0625
    data.vel[0, 1] = [.125, 0., 0.]
    data.vel[:, 3] = [8., 0., 0.]
    data.support[:] = [.25, .375][:nenv] + [.25] * max(nenv - 2, 0)
    data.temperature[:] = [300., 310., 295., 305.]
    data.dt[:] = .015625
    data.material_params[..., 1] = .5
    return data


def _sim(*terms, data=None):
    data = _state() if data is None else data
    sim = Sim(XML, nenv=data.nenv, device='reference')
    sim.attach(ns.sph.Options(CONFIG, data, terms=terms))
    return sim


def _row(fields, env):
    return {name: value[env:env + 1] for name, value in fields.items()}


def test_heat_transport_after_step():
    constants = dict(conductivity=.5, heat_capacity=2., fixed=False, boundary_heat_rate=0.)
    sim, plain = _sim(ns.ops.Use('sph_heat_transport', **constants)), _sim()
    sim.step()
    plain.step()
    fields = frame(plain)
    dt = plain.solver('sph').read('dt')['dt']
    conduct = ops.reference('sph_heat_transport')
    expected = np.empty_like(fields['temperature'])
    for env in range(len(expected)):
        row = _row(fields, env)
        shape = row['mass'].shape
        expected[env] = conduct(row['pos'], row['mass'], row['density'], row['temperature'],
                                np.full(shape, .5, np.float32), np.full(shape, 2., np.float32),
                                fields['support'][env], dt[env:env + 1], row['valid'], row['pair'],
                                row['pair_valid'], np.zeros(shape, bool), np.zeros(shape, np.float32))['temperature'][0]
    assert not np.array_equal(expected, fields['temperature'])
    actual = sim.solver('sph').read('pos', 'temperature')
    assert_array_equal(actual['pos'], fields['pos'])
    assert_allclose(actual['temperature'], expected, rtol=1e-6, atol=1e-5)
