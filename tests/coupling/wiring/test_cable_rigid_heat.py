"""cable_rigid_heat switched on in the cable-rigid link, against the reference on the same state."""

import inspect

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.coupling.cable_rigid.cable_rigid_step import host as cable_rigid_step
from neuron_sim.coupling.solver import Link, Options
from neuron_sim.runtime import loader
from neuron_sim.sim import Sim
from tests.chip.coupling.test_cable_rigid_step import DT, MATERIALS, XML, _target
from tests.support.cases import cable_rigid_sequence as sequence

JOINTS = np.array([[0, 1], [4, 2]], np.int32)
CONSTANTS = dict(node_capacity=2., body_capacity=4., joints=JOINTS, contact_length=.5, resistance=.25)


def attaching(enable, pair, **options):
    """A stand-in for a link's ``enable`` that attaches the same arrays through ``Options(Link(...))``."""
    parameters = inspect.signature(enable).parameters

    def attach(sim, *args, **kwargs):
        arrays = {}
        for name, value in inspect.signature(enable).bind(sim, *args, **kwargs).arguments.items():
            if parameters[name].kind is inspect.Parameter.VAR_KEYWORD:
                arrays.update(value)
            elif name != 'sim':
                arrays[name] = value
        sim.attach(Options(Link(*pair, **arrays), **options))
        return sim.solver('coupling')

    return attach


def build(module, pair, start, **options):
    """Run ``start()`` with ``module.enable`` attaching the link with ``options``; returns what it returns."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'enable', attaching(module.enable, pair, **options))
        return start()


def temperatures(count, width, offset):
    return (offset + np.arange(count * width, dtype=np.float32).reshape(count, width) / 8).astype(np.float32)


def _sim(count, **options):
    data = sequence.inputs(count, False, 5)
    target = _target(loader.put_model(loader.compile_source(XML)), next(sequence.frames(data)), 0)
    mounts = tuple(cable_rigid_step.EndpointBinding(int(identity), 5, link + 1, tuple(data['anchor'][0, link]),
                                                    coordinate=float(data['coordinate'][0, link]))
                   for link, identity in enumerate(data['connection_id'][0]))
    sim = Sim(XML, count, 'reference')
    sim.attach(Options(Link('cable', 'rigid', target=target, bindings=MATERIALS, endpoints=mounts,
                            link_stiffness=data['stiffness'] / 4, link_damping=data['damping']), **options))
    sim.write(qpos=data['phase'], qvel=data['spin'])
    sim.solver('coupling').write(target=target, endpoints=mounts, speed=-.125, link_rest_length=.375)
    return sim


def test_cable_rigid_heat():
    temperature = dict(body=temperatures(3, 3, 320))
    plain = _sim(3, temperature=temperature)
    heated = _sim(3, temperature=temperature, terms=(ops.Use('cable_rigid_heat', **CONSTANTS),))
    plain.step()
    heated.step()
    before = plain.solver('coupling').read('temperature', 'temperature_body')
    # joint nodes 0 and 4 are the two ends of the one cable; they bound segments 0 and 3
    node_temperature = np.zeros((3, 5), np.float32)
    node_temperature[:, [0, 4]] = before['temperature'][:, 0, [0, 3]]
    expected = ops.reference('cable_rigid_heat')(node_temperature, before['temperature_body'], dt=np.float32(DT),
                                                 **CONSTANTS)
    actual = heated.solver('coupling').read('temperature', 'old_temperature', 'temperature_body')
    assert_array_equal(actual['temperature'][:, 0, [0, 3]], expected.node_temperature[:, [0, 4]])
    assert_array_equal(actual['temperature'][:, 0, 1:3], before['temperature'][:, 0, 1:3])
    assert_array_equal(actual['old_temperature'], actual['temperature'])
    assert_array_equal(actual['temperature_body'], expected.body_temperature)
    assert not np.array_equal(actual['temperature_body'], before['temperature_body'])
    heated.step()
    plain.step()
    assert not np.array_equal(heated.solver('coupling').read('temperature')['temperature'],
                              plain.solver('coupling').read('temperature')['temperature'])
    heated.solver('coupling').reset()
    assert_array_equal(heated.solver('coupling').read('temperature_body')['temperature_body'], temperature['body'])
