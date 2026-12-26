"""An FEM environment whose state is not finite passes through the FEM terms; the other environments step on.

The FEM advance has no finiteness check, so a diverged environment carries NaN positions or temperatures into the
terms, while the term operators refuse a non-finite input for the whole batch. The term entries run their operators
on a finite stand-in for such a row and keep its old values (neuron_sim/fem/wiring/_rows.py).
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import fem, ops
from neuron_sim.fem.solver import OPERATORS
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML
from tests.fem.wiring.test_fem_open_interface_heat import CONSTANTS as OPEN_INTERFACE
from tests.fem.wiring.test_fem_phase_enthalpy import CONSTANTS as PHASE
from tests.fem.wiring.test_fem_relaxation_heat import CONSTANTS as RELAXATION

NENV = 3
DEVICES = ('reference', pytest.param('sim', marks=pytest.mark.simulator))


def _faces(mesh):
    return ops.reference('fem_boundary_mesh')(mesh.reference, mesh.tets, mesh.reference[None]).faces


def _owner(mesh):
    """The tetrahedron of each face of :func:`_faces`."""
    surface = ops.reference('fem_boundary_mesh')(mesh.reference, mesh.tets, mesh.reference[None])
    return surface.owner.astype(np.int32)


def _interface(mesh):
    faces = _faces(mesh)
    face_a, face_b = np.array([0]), np.array([len(faces) - 1])
    return dict(points_a=mesh.reference[faces[face_a]].mean(axis=1).astype(np.float32), face_a=face_a,
                points_b=mesh.reference[faces[face_b]].mean(axis=1).astype(np.float32), face_b=face_b,
                capacity=np.float32(2), resistance=np.float32(.5), active=True)


def _tie(mesh):
    surface = ops.reference('fem_boundary_mesh')(mesh.reference, mesh.tets, mesh.reference[None])
    nodes_a, nodes_b = surface.faces[surface.owner == 0][:2], surface.faces[surface.owner == 1][:2]
    weights = np.tile(np.array([.25, .25, .5], np.float32), (2, 1))
    return dict(nodes_a=nodes_a, weights_a=weights, nodes_b=nodes_b, weights_b=weights, area=.5,
                normal_stiffness=40., tangent_stiffness=10., normal_damping=1., tangent_damping=.5, active=True)


def _terms(mesh):
    """{term: constants} of every FEM term this file steps."""
    faces = _faces(mesh)
    return {
        'fem_interface_tie': _tie(mesh),
        'fem_hydrostatic_face': dict(faces=faces, plane_point=np.array([0, 0, .5], np.float32),
                                     plane_normal=np.array([0, 0, 1], np.float32), density=2., gravity=9.81),
        'fem_thermoelastic_work': dict(reference_temperature=np.float32(272), alpha=np.float32(1e-3),
                                       heat_capacity=np.float32(4)),
        'fem_aniso_conduction': dict(axes=np.eye(3, dtype=np.float32), conductivity=np.array([2, .5, 1], np.float32),
                                     nodal_capacity=np.float32(3)),
        'fem_thermal_boundary': dict(faces=faces, heat_flux=np.float32(.5), conduction_power=np.float32(0),
                                     nodal_capacity=np.float32(2), target_temperature=np.float32(290)),
        'fem_volume_heat': dict(heat_capacity=np.float32(4), source=np.float32(2),
                                corner_source=np.array([[1, 0, 0, 0], [0, .5, 0, 0]], np.float32),
                                conductivity=np.float32(1.5), faces=faces, ambient=np.float32(280),
                                coefficient=np.float32(.5), insulated=False),
        'fem_surface_radiation': dict(heat_capacity=np.float32(4), emissivity=np.float32(.5),
                                      ambient=np.float32(300)),
        'fem_interface_heat': _interface(mesh),
        'fem_surface_convection': dict(faces=faces, capacity=np.float32(2), ambient=np.float32(290),
                                       coefficient=np.float32(.5), insulated=False),
        'fem_heat_transfer': dict(conductivity=np.float32(1.5), heat_capacity=np.float32(4),
                                  heat_flux=np.float32(.25), convection=np.float32(.5), ambient=np.float32(280)),
        'fem_implicit_heat': dict(conductivity=np.float32(1.5), heat_capacity=np.float32(4), iterations=3,
                                  source=np.float32(2)),
        'fem_damping_heat': dict(conversion=np.float32(.75), nodal_capacity=np.float32(3)),
        # one chamber per tet: the mesh's two tets share only an edge, so their boundary is no single shell
        'fem_chamber_heat': dict(faces=faces, cavity=_owner(mesh), capacity=np.float32(2),
                                 gas_capacity=np.float32(10), gamma=np.float32(1.4),
                                 external_pressure=np.float32(1), coefficient=np.float32(.5), insulated=False,
                                 active=True, internal_energy=np.float32(100), previous_volume=np.float32(.3)),
        'fem_relaxation_heat': RELAXATION,
        'fem_open_interface_heat': OPEN_INTERFACE,
        'fem_plastic_heat': dict(heat_fraction=np.float32(.9), heat_capacity=np.float32(3)),
        'fem_phase_enthalpy': PHASE,
    }


# (terms, the field written non-finite in environment 1)
CASES = [
    (('fem_hydrostatic_face',), 'position'),
    (('fem_interface_tie',), 'position'),
    (('fem_interface_tie',), 'velocity'),
    (('fem_thermoelastic_work',), 'position'),
    (('fem_thermoelastic_work',), 'temperature'),
    (('fem_aniso_conduction',), 'position'),
    (('fem_thermal_boundary',), 'position'),
    (('fem_volume_heat',), 'position'),
    (('fem_surface_radiation',), 'position'),
    (('fem_interface_heat',), 'position'),
    (('fem_surface_convection',), 'position'),
    (('fem_surface_convection', 'fem_heat_transfer'), 'temperature'),
    (('fem_heat_transfer',), 'temperature'),
    (('fem_implicit_heat',), 'temperature'),
    (('fem_damping_heat',), 'temperature'),
    (('fem_chamber_heat',), 'temperature'),
    (('fem_relaxation_heat',), 'temperature'),
    (('fem_open_interface_heat',), 'temperature'),
    (('fem_plastic_heat',), 'temperature'),
]


def _stepped(device, names, nan=None, history=False):
    """The FEM state before and after one step with the terms ``names``; ``nan`` written into environment 1
    before the step."""
    mesh, data = _case(NENV)
    constants = _terms(mesh)
    sim = Sim(XML, NENV, device)
    sim.attach(fem.Options(mesh, data, history=history,
                           terms=tuple(ops.Use(name, **constants[name]) for name in names)))
    solver = sim.solver('fem')
    if nan is not None:
        value = solver.read(nan)[nan]
        value[1] = np.nan
        solver.write(**{nan: value})
    before = solver.read()
    sim.step()
    return before, solver.read()


def _sim(device, names, nan=None, history=False):
    return _stepped(device, names, nan, history)[1]


def _written(names):
    """The FEM fields the terms ``names`` write."""
    return {target.partition('.')[2] for name in names for target in OPERATORS[name].writes.values()}


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('names, nan', CASES, ids=['+'.join(names) + f'-{nan}' for names, nan in CASES])
def test_a_diverged_environment_passes_through(device, names, nan):
    history = 'fem_plastic_heat' in names
    start, held = _stepped(device, names, nan, history)
    clean = _sim(device, names, history=history)
    for name in held:
        assert_array_equal(held[name][[0, 2]], clean[name][[0, 2]], err_msg=name)
    # the advance carries the temperature and the term fields and zeroes external_force; a held row keeps that
    for name in _written(names):
        expected = np.zeros_like(start[name][1]) if name == 'external_force' else start[name][1]
        assert_array_equal(held[name][1], expected, err_msg=name)
    assert not np.isfinite(held[nan][1]).all()


@pytest.mark.parametrize('device', DEVICES)
def test_a_diverged_enthalpy_passes_through_the_phase_term(device):
    names = ('fem_phase_enthalpy',)
    held = _sim(device, names, 'enthalpy')
    clean = _sim(device, names)
    for name in held:
        assert_array_equal(held[name][[0, 2]], clean[name][[0, 2]], err_msg=name)
    assert np.isnan(held['enthalpy'][1]).all()
    # the temperature of a row whose enthalpy is not finite is not finite either
    assert np.isnan(held['temperature'][1]).all()


@pytest.mark.parametrize('device', DEVICES)
def test_every_environment_diverged_runs_no_operator(device):
    mesh, data = _case(NENV)
    constants = _terms(mesh)
    names = ('fem_surface_convection', 'fem_heat_transfer')
    sim = Sim(XML, NENV, device)
    sim.attach(fem.Options(mesh, data, terms=tuple(ops.Use(name, **constants[name]) for name in names)))
    solver = sim.solver('fem')
    temperature = np.full_like(solver.read('temperature')['temperature'], np.nan)
    solver.write(temperature=temperature)
    sim.step()
    assert np.isnan(solver.read('temperature')['temperature']).all()


def test_finite_rows_are_bit_identical():
    from neuron_sim.fem.wiring import _rows

    calls = []

    @_rows.held('temperature', writes=('temperature',))
    def run(temperature, scale):
        calls.append(temperature)
        return {'temperature': temperature * scale}

    temperature = np.arange(6, dtype=np.float32).reshape(3, 2)
    out = run(temperature, np.float32(2))
    assert calls[-1] is temperature
    assert_array_equal(out['temperature'], temperature * 2)
    bad = temperature.copy()
    bad[1, 0] = np.inf
    out = run(temperature=bad, scale=np.float32(2))
    assert np.isfinite(calls[-1]).all()
    assert_array_equal(out['temperature'][[0, 2]], temperature[[0, 2]] * 2)
    assert_array_equal(out['temperature'][1], bad[1])
    bad[:] = np.nan
    count = len(calls)
    out = run(bad, np.float32(2))
    assert len(calls) == count and np.isnan(out['temperature']).all()


def test_an_empty_batch_runs_the_term_unchanged():
    """nenv=0: the guard marks no row and calls the entry as it is."""
    from neuron_sim.fem.wiring import _rows
    from neuron_sim.fem.wiring.fem_plastic_heat import _strains

    calls = []

    @_rows.held('temperature', 'position', writes=('temperature',))
    def run(temperature, position):
        calls.append(temperature)
        return {'temperature': temperature + 1}

    temperature = np.zeros((0, 6), np.float32)
    out = run(temperature, np.zeros((0, 6, 3), np.float32))
    assert len(calls) == 1 and calls[0] is temperature and out['temperature'].shape == (0, 6)
    assert _rows.nonfinite(temperature, np.zeros((0, 6, 3), np.float32)).shape == (0,)
    empty = np.zeros((0, 2), np.float32)
    bad = _strains(dict(material_index=np.array([2, 0]), valid=np.zeros((0, 2), bool),
                        plastic=np.array([True, False, False]), previous_equivalent_plastic_strain=empty,
                        equivalent_plastic_strain=empty))
    assert bad.shape == (0,) and bad.dtype == bool
