"""Trainium: inertial loads of material points in an accelerating, rotating frame, against the NumPy reference with the
simulator test's checks."""

import pytest

from tests.rigid.loads import test_noninertial_frame_load as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('case,nenv', simulated.CASES)
def test_frame_load_on_trainium(case, nenv):
    from neuron_sim.rigid.loads.noninertial_frame_load import kernel as load
    from tests.support import kernel_contract_checks as _testing

    args, options = simulated._inputs(case, nenv)
    expected = simulated.numpy_ref(*args, **options)
    with _testing.trainium_only() as scope:
        actual = load.noninertial_frame_load(*args, **options)
    assert scope.launches == (nenv + 127) // 128
    simulated._check(case, actual, expected, options)


def test_reuse_on_trainium():
    """One kernel with two environments per partition, run twice with new selections and inputs."""
    from neuron_sim.rigid.loads.noninertial_frame_load import kernel as load
    from tests.support import kernel_contract_checks as _testing

    kernel = load.build(3, G=2)
    args, options = simulated._inputs('mixed', 129)
    for _ in range(2):
        expected = simulated.numpy_ref(*args, **options)
        with _testing.trainium_only() as scope:
            actual = kernel.run(*args, **options)
        assert scope.launches == 1
        simulated._check('reuse', actual, expected, options)
        options['selected'] = ~options['selected']
        args[3][:] *= .5
        args[5][:] *= -1
