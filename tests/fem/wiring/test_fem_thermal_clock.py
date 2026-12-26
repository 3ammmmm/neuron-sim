import numpy as np
import pytest
from numpy.testing import assert_allclose

from neuron_sim import fem, ops
from neuron_sim.fem.core.fem_step_state import elastic_inputs
from neuron_sim.fem.wiring import fem_thermal_clock as glue
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML
from tests.fem.wiring.test_fem_linear_implicit import all_valid, check_written, stepped
from tests.fem.wiring.test_fem_thermal_strain import per_tet


def test_fem_thermal_clock_advance():
    mesh, _ = _case()
    faces = ops.reference('fem_boundary_mesh')(mesh.reference, mesh.tets, mesh.reference[None]).faces
    constants = dict(mechanical_dt=np.float32(1 / 128), thermal_period=np.float32(1 / 128), max_substeps=4,
                     faces=faces, capacity=np.float32(2), ambient=np.float32(290), coefficient=np.float32(.5),
                     thermal_fixed=False, insulated=False)
    mesh, entry, after = stepped(all_valid, advance=ops.Use('fem_thermal_clock', **constants))
    assert np.all(entry['next_thermal_time'] == np.float32(1 / 128)) and not np.any(entry['clock_time'])
    result = ops.reference('fem_thermal_clock')(
        entry['position'], entry['velocity'], entry['temperature'], entry['clock_time'], entry['pending_heat'],
        entry['pending_dt'], entry['next_thermal_time'], entry['remaining_dt'], entry['dt'][:, 0],
        constants['mechanical_dt'], constants['thermal_period'], 4, entry['acceleration'], entry['fixed'],
        constants['capacity'], constants['ambient'], constants['coefficient'], False, False,
        reference=mesh.reference, tets=mesh.tets, faces=faces, lame_lambda=per_tet(mesh, 'lame_lambda'),
        lame_mu=per_tet(mesh, 'lame_mu'), bulk=per_tet(mesh, 'bulk'), shear=per_tet(mesh, 'shear'),
        density=entry['density'])
    assert np.all(result.updates > 0)
    check_written(after, dict(position=result.position, velocity=result.velocity, temperature=result.temperature,
                              clock_time=result.time, pending_heat=result.pending_heat,
                              pending_dt=result.pending_dt, next_thermal_time=result.next_thermal_time,
                              remaining_dt=result.remaining_dt), entry, kept=('reaction',))



def clock_constants(mesh):
    faces = ops.reference('fem_boundary_mesh')(mesh.reference, mesh.tets, mesh.reference[None]).faces
    return dict(mechanical_dt=np.float32(1 / 128), thermal_period=np.float32(1 / 128), max_substeps=4,
                faces=faces, capacity=np.float32(2), ambient=np.float32(290), coefficient=np.float32(.5),
                thermal_fixed=False, insulated=False)


def two_densities(data):
    """Every element valid; environments 0-2 carry a second density row."""
    data.valid[:] = True
    data.density[:3] = [30, 60]


def glue_inputs(prepare):
    """The inputs the advance hands the glue, built from the test case after ``prepare(data)``."""
    mesh, data = _case()
    prepare(data)
    inputs = elastic_inputs(mesh, data)
    count, nodes = data.nenv, mesh.nnode
    inputs.update(temperature=data.temperature, external_force=np.zeros((count, nodes, 3), np.float32),
                  pending_heat=np.zeros((count, nodes), np.float32), clock_time=np.zeros(count, np.float32),
                  pending_dt=np.zeros(count, np.float32), remaining_dt=np.zeros(count, np.float32),
                  next_thermal_time=np.full(count, 1 / 128, np.float32))
    return mesh, inputs


def test_fem_thermal_clock_kernel_gets_one_density_row_per_launch(monkeypatch):
    """Off cpu the glue launches once per distinct density row, with that row as a (element,) array."""
    mesh, inputs = glue_inputs(two_densities)
    constants = clock_constants(mesh)
    expected = glue.run(dict(inputs), **constants)
    launched = []
    original = ops.run

    def kernel_like(name, *args, density, device, **kwargs):
        assert name == 'fem_thermal_clock' and device == 'sim'
        assert density.shape == (len(kwargs['tets']),)
        launched.append((len(args[0]), tuple(density.tolist())))
        rows = np.ascontiguousarray(np.broadcast_to(density, (len(args[0]), len(density))))
        return original(name, *args, density=rows, device='reference', **kwargs)

    monkeypatch.setattr(ops, 'run', kernel_like)
    actual = glue.run(dict(inputs, device='sim'), **constants)
    assert sorted(launched) == [(3, (30.0, 60.0)), (4, (24.0, 48.0))]
    assert set(actual) == set(expected)
    for name, value in expected.items():
        assert actual[name].shape == value.shape and actual[name].dtype == value.dtype, name
        assert_allclose(actual[name], value, rtol=1e-6, atol=1e-7, err_msg=name)


def advanced_on(device_name, prepare):
    """One step with ``Options(advance=fem_thermal_clock)`` on ``device_name``; returns the FEM state."""
    mesh, data = _case()
    prepare(data)
    sim = Sim(XML, data.nenv, device_name)
    sim.attach(fem.Options(mesh, data, advance=ops.Use('fem_thermal_clock', **clock_constants(mesh))))
    sim.step()
    return sim.solver('fem').read()


@pytest.mark.simulator
@pytest.mark.parametrize('prepare', [all_valid, two_densities], ids=['one-density', 'two-densities'])
def test_fem_thermal_clock_advance_in_the_simulator(prepare):
    actual, expected = advanced_on('simulator', prepare), advanced_on('cpu', prepare)
    for name in glue.CLOCK:
        assert_allclose(actual[name], expected[name], rtol=1e-4, atol=1e-5, err_msg=name)
