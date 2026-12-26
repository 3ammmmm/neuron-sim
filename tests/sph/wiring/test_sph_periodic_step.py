"""The step variant ``advance='periodic'`` against ``sph_periodic_step`` on the state the step starts from.

Also defines ``BOX``, ``box_state``, ``periodic`` and ``STATE``, which the other periodic tests import.
"""

import importlib
import inspect

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph import solver as sph_solver
from neuron_sim.sph.core.sph_split_merge.reference import APPLIED
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_compression_loss import state
from tests.sph.wiring.test_sph_implicit_viscosity import close, groups

BOX = ns.sph.Config(4, 6, origin=(-.5,) * 3, cell_size=.5, periodic=(True, False, False), box_size=(1., 1., 1.))
STATE = ('pos', 'vel', 'mass', 'valid', 'smoothing_length', 'material_params', 'support', 'external_force', 'dt',
         'crossings', 'temperature')


def box_state(config=BOX):
    """``state`` with particles 1 and 3 at opposite faces of the periodic x axis; particle 3 crosses it in one step."""
    data = state(config)
    data.pos[:, 1] = [-.46875, 0., 0.]
    data.pos[:, 3] = [.49609375, 0., 0.]
    data.vel[:, 3] = [.5, 0., 0.]
    return data


def periodic(data, config=BOX, **options):
    """One step from ``data`` with ``advance='periodic'``; returns the simulation and the ``STATE`` it started from."""
    sim = ns.Sim(XML, data.nenv, device='reference', dtype=data.dtype)
    sim.attach(ns.sph.Options(config, data, advance='periodic', **options))
    fields = sim.solver('sph').read(*STATE)
    sim.step()
    return sim, fields


def test_periodic_step_variant():
    sim, fields = periodic(box_state())

    def expected(group, radius):
        params = group['material_params']
        result = ops.reference('sph_periodic_step')(
            group['pos'], group['vel'], group['mass'], group['valid'], BOX.origin, BOX.box_size, BOX.periodic, radius,
            params[..., 0], params[..., 1], group['external_force'], group['dt'], eos='linear',
            crossings=group['crossings'])
        return {name: result[name] for name in ('pos', 'vel', 'crossings', 'density')}

    want = groups(fields, expected)
    assert want['crossings'][:, 3, 0].tolist() == [1, 1]
    close(sim.solver('sph').read(*want), want)


def test_periodic_axes_need_the_periodic_advance():
    with pytest.raises(ValueError, match="advance='periodic'"):
        ns.Sim(XML, 2, device='reference').attach(ns.sph.Options(BOX, box_state()))
    with pytest.raises(ValueError, match='box_size'):
        ns.sph.Config(4, 6, periodic=(True, False, False))


def test_periodic_advance_refuses_pairs_without_minimum_images():
    """Terms on non-periodic pairs are refused at attach; frame-based queries raise when called."""
    term = ns.ops.Use('sph_heat_transport', conductivity=.5, heat_capacity=2., fixed=False, boundary_heat_rate=0.)
    data = box_state()
    with pytest.raises(ValueError, match='minimum images'):
        ns.Sim(XML, data.nenv, device='reference', dtype=data.dtype).attach(
            ns.sph.Options(BOX, data, advance='periodic', terms=(term,)))
    sim = ns.Sim(XML, data.nenv, device='reference', dtype=data.dtype)
    sim.attach(ns.sph.Options(BOX, data, advance='periodic'))
    with pytest.raises(NotImplementedError, match='sph_periodic_transport'):
        sim.query('sph_step_budget')


def test_every_frame_term_is_excluded_by_the_periodic_advance():
    """Every before or after row whose glue reads ``wiring._frame`` is listed in ``PERIODIC_EXCLUDED``."""
    reading = set()
    for name, stage in sph_solver.OPERATORS.items():
        if stage.mode in ('before', 'after') and stage.entry is not None:
            module = importlib.import_module(stage.entry.__module__)
            if 'neuron_sim.sph.wiring._frame' in inspect.getsource(module):
                reading.add(name)
    assert reading
    assert reading <= set(sph_solver.PERIODIC_EXCLUDED)
    assert set(sph_solver.PERIODIC_EXCLUDED) <= set(sph_solver.OPERATORS)


def test_periodic_advance_refuses_tools_without_minimum_images():
    """The remap, topology and flux tools and the section query use no minimum images; they raise here."""
    data = box_state()
    sim = ns.Sim(XML, data.nenv, device='reference', dtype=data.dtype)
    sim.attach(ns.sph.Options(BOX, data, advance='periodic', conformation=True))
    target = dict(target_pos=np.zeros((data.nenv, 1, 3), np.float32), target_valid=np.ones((data.nenv, 1), bool))
    with pytest.raises(NotImplementedError, match='sph_periodic_remap'):
        sim.tool('sph_cloud_remap', heat_capacity=2., **target)
    with pytest.raises(NotImplementedError, match='sph_periodic_remap'):
        sim.tool('sph_visco_remap', material=np.zeros((data.nenv, 1), np.int32), modulus=1., relaxation_time=1.,
                 **target)
    with pytest.raises(NotImplementedError, match='minimum images'):
        sim.tool('sph_topology_transfer', request=np.zeros((data.nenv, 1, 2), np.int64),
                 request_valid=np.zeros((data.nenv, 1), bool), request_generation=np.zeros((data.nenv, 1, 2), np.int64))
    with pytest.raises(NotImplementedError, match='sph_periodic_section'):
        sim.query('sph_section_flux', center=np.zeros(3, np.float32), half_edges=np.eye(3, dtype=np.float32)[1:],
                  heat_capacity=2.)
    with pytest.raises(NotImplementedError, match='minimum images'):
        sim.tool('sph_flux_control', start=np.zeros((data.nenv, 4, 3), np.float32), center=np.zeros((1, 3)),
                 normal=np.array([[1., 0., 0.]]), radius=np.array([1.]), target=0., frame=np.ones(data.nenv, np.int64),
                 applied_mass=0., lower=-1., upper=1., kp=.5, ki=.1)


def test_split_merge_takes_minimum_images():
    """A merge across the periodic x face lands at the face and wraps; split products wrap with the parent's count."""
    data = box_state()
    sim = ns.Sim(XML, data.nenv, device='reference', dtype=data.dtype)
    sim.attach(ns.sph.Options(BOX, data, advance='periodic'))
    solver = sim.solver('sph')
    ids = solver.read('particle_id')['particle_id']
    one = np.ones((data.nenv, 1), bool)
    merge = sim.tool('sph_split_merge', request=ids[:, None, [1, 3]], request_valid=one)
    assert (merge['status'] == APPLIED).all()
    merged = solver.read('pos', 'valid', 'crossings', 'smoothing_length')
    # Slot 3 holds the lower id and survives: (1 * .49609375 + 1.25 * (1 - .46875)) / 2.25 = .515625 -> -.484375.
    assert merged['pos'][:, 3].tolist() == [[-.484375, 0., 0.]] * data.nenv
    assert merged['crossings'][:, 3].tolist() == [[1, 0, 0]] * data.nenv
    assert not merged['valid'][:, 1].any() and not merged['crossings'][:, 1].any()
    split = sim.tool('sph_split_merge', request=np.stack((ids[:, 3], np.full(data.nenv, -1)), -1)[:, None],
                     request_valid=one)
    assert (split['status'] == APPLIED).all()
    final = solver.read('pos', 'valid', 'crossings')
    quarter = merged['smoothing_length'][:, 3] / 4
    # The parent slot moves by -h/4 past the low face and wraps back; the product in slot 1 stays inside.
    assert final['valid'][:, [1, 3]].all()
    np.testing.assert_allclose(final['pos'][:, 3, 0], -.484375 - quarter + 1, atol=1e-6)
    np.testing.assert_allclose(final['pos'][:, 1, 0], -.484375 + quarter, atol=1e-6)
    assert final['crossings'][:, 3].tolist() == [[0, 0, 0]] * data.nenv
    assert final['crossings'][:, 1].tolist() == [[1, 0, 0]] * data.nenv
