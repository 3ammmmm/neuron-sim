"""fem_volume_heat on the NeuronCore: the simulator cases against the reference, with the simulator tolerances."""

import pytest

from tests.fem.thermal import test_fem_volume_heat as simulator
from neuron_sim.fem.thermal.fem_volume_heat.static import BINDING
from tests.support.chip_mirror import device_only, on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize(('case', 'volume', 'nenv'), [
    ('constant', 'reference', 1), ('linear', 'current', 7), ('shared', 'reference', 7),
    ('shared', 'current', 129), ('fixed', 'current', 7), ('flat', 'current', 7),
    ('flat', 'reference', 1), ('inverted', 'current', 7), ('zero', 'current', 7), ('empty', 'current', 1),
])
def test_fields(case, volume, nenv):
    """``simulator.test_fields`` with the launches counted on the device instead of in ``nki.simulate``."""
    import numpy as np

    from neuron_sim.fem.thermal.fem_volume_heat import kernel as fem
    from neuron_sim.runtime.conv import CAPACITY

    mesh, options = simulator._case(case, nenv)
    expected = simulator.numpy_ref(simulator.REFERENCE, mesh, volume=volume, **options)
    group = 2 if case == 'inverted' else 1
    kernel = fem.build(simulator.REFERENCE, mesh, G=group, volume=volume)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    with device_only() as launches:
        result = kernel.run(**options)
    assert launches == [kernel.segment] * ((nenv + 128 * group - 1) // (128 * group))
    simulator._kernel_check(result, expected, mesh, options)
    if case == 'flat' and volume == 'current':
        np.testing.assert_array_equal(result.element_power[:, 0], 0.)
    if case == 'fixed':
        np.testing.assert_array_equal(result.fixed_heat[0], -result.nodal_heat[0])


@pytest.mark.parametrize(('case', 'nenv', 'steps'), [
    ('uniform', 1, 1), ('linear', 1, 1), ('shared', 7, 1), ('material', 7, 2), ('convection', 7, 2),
    ('release', 7, 2), ('collapsed', 7, 1), ('inactive', 7, 1), ('repeated', 7, 1), ('mixed', 129, 1),
    ('remesh', 7, 2), ('advance', 7, 3),
])
def test_conduction(case, nenv, steps):
    """``simulator.test_conduction`` with the launches counted on the device instead of in ``nki.simulate``."""
    import numpy as np

    from neuron_sim.fem.thermal.fem_volume_heat import kernel as fem
    from neuron_sim.runtime.conv import CAPACITY

    args = simulator._thermal_case(case, nenv)
    group = 2 if case == 'inactive' else 1
    kernel = fem.build_conduction(len(args['reference']), len(args['tets']), len(args['faces']), G=group)
    assert (kernel.segment, kernel.reads, kernel.writes) == (BINDING.segment, BINDING.reads, BINDING.writes)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    batches = (nenv + 128 * group - 1) // (128 * group)
    for step in range(steps):
        if step and case == 'material':
            args['conductivity'][:, 0] = 0
            args['conductivity'][:, 1] *= 2
        elif step and case == 'convection':
            args['insulated'][:] = True
        elif step and case == 'release':
            args['fixed'][:] = False
            args['capacity'][:, 0] = 2
        elif step and case == 'remesh':
            args['reference'][1, 0] += .25
            args['tets'] = args['tets'][::-1, [1, 0, 2, 3]]
            args['faces'] = np.array([[1, 2, 4], [1, 2, 3]])
        expected = simulator.conduction(**args)
        with device_only() as launches:
            result = kernel.run(**args)
        assert launches == [kernel.segment] * batches
        simulator._check_conduction(result, expected, args)
        if case == 'linear':
            np.testing.assert_array_equal(result.flux[0, 0], [-6, 12, -18])
            np.testing.assert_array_equal(result.conducted_heat[0], [2, -1, 2, -3, 0, 0])
        elif case == 'release':
            assert np.any(result.temperature[:, 0] != 0) == bool(step)
            assert np.any(result.fixed_heat[:, 0] != 0) == (not step)
        elif case == 'convection':
            assert np.any(result.surface_heat != 0) == (not step)
        if case in ('advance', 'release'):
            args['temperature'] = result.temperature


test_nki_no_nodes = on_chip(simulator.test_nki_no_nodes)
