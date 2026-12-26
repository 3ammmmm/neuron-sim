"""A diverged environment must not reach the other environment that shares its partition.

With two environments per partition, a NaN pose in one of them makes the support and witness searches return the
"not found" index. The convex contact kernel must keep that index inside the environment's own row, so the
neighbour's contacts are unchanged and the diverged environment reports none.
"""

import mujoco
import numpy as np
import pytest

from tests.contact.convex_ccd.test_narrowphase_convex_convex import _boxes, _inputs


@pytest.mark.simulator
def test_nan_environment_keeps_partition_neighbour():
    from neuron_sim.contact.convex_ccd.narrowphase_convex_convex import kernel
    from tests.support import kernel_contract_checks as _testing

    mjm = _boxes()
    sources = [mujoco.MjData(mjm) for _ in range(2)]
    for state in sources:
        state.qpos[:3] = [.25, 0, 1.75]
    model, data, refs = _inputs(mjm, sources, np.float32)
    assert [ref.ncon for ref in refs] == [4, 4]
    built = kernel.build(model, 2)
    assert built.G == 2
    xmat = data.geom_xmat.copy()
    xmat[0] = np.nan
    with _testing.simulator_only():
        clean = _testing._outputs(model, data, built, 'sim')
    with _testing.simulator_only():
        mixed = _testing._outputs(model, data.replace(geom_xmat=xmat), built, 'sim')
    np.testing.assert_array_equal(clean['ncon'].reshape(-1), [4, 4])
    for name in built.writes:
        np.testing.assert_array_equal(mixed[name][1], clean[name][1], err_msg=name)
    assert mixed['ncon'].reshape(-1)[0] == 0
