"""The ``before`` term ``sph_viscoelastic_history`` against the operator on the frame the step starts from."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.core.sph_fluid_step.reference import _poly6
from neuron_sim.sph.wiring._frame import frame
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_scalar_transport import CONFIG, cloud

CONSTANTS = dict(modulus=2., relaxation_time=.5)


def test_viscoelastic_history_before_step():
    data = cloud()
    plain = ns.Sim(XML, data.nenv, device='reference')
    plain.attach(ns.sph.Options(CONFIG, data))
    solver = plain.solver('sph')
    fields = frame(plain)
    pair, flags = fields['pair'], fields['pair_valid']
    env, slot = np.nonzero(flags)
    grad_i = np.zeros((*flags.shape, 3), np.float32)
    grad_i[env, slot] = _poly6(fields['pos'], fields['mass'], fields['active'], fields['support'][0], env,
                               pair[env, slot])[1]
    identity = np.broadcast_to(np.eye(3, dtype=np.float32), (2, 4, 3, 3))
    expected = ops.reference('sph_viscoelastic_history')(
        fields['pos'], fields['vel'], fields['mass'], fields['density'], fields['valid'], pair, flags, grad_i,
        identity, data.material_id.astype(np.int32), fields['material_id'], 2., .5, solver.read('dt')['dt'])
    assert not np.array_equal(expected['vel'], fields['vel'])
    assert not np.array_equal(expected['conformation'], identity)
    solver.write(vel=expected['vel'])
    plain.step()

    sim = ns.Sim(XML, data.nenv, device='reference')
    sim.attach(ns.sph.Options(CONFIG, data, terms=(ns.ops.Use('sph_viscoelastic_history', **CONSTANTS),),
                              conformation=True))
    sim.step()
    actual = sim.solver('sph').read('pos', 'vel', 'conformation', 'history_material')
    reference = solver.read('pos', 'vel')
    assert_array_equal(actual['pos'], reference['pos'])
    assert_array_equal(actual['vel'], reference['vel'])
    assert_array_equal(actual['conformation'], expected['conformation'])
    assert actual['history_material'].dtype == np.int32
    assert_array_equal(actual['history_material'], expected['history_material'])


def test_viscoelastic_history_needs_conformation():
    with pytest.raises(ValueError, match='conformation'):
        ns.Sim(XML, 2, device='reference').attach(ns.sph.Options(CONFIG, cloud(), terms=(
            ns.ops.Use('sph_viscoelastic_history', **CONSTANTS),)))
