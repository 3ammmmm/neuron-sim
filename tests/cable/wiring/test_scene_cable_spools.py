"""Cable spool tables as a tool over the node slots of the attached cables."""

import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from tests.cable.core.test_scene_cable_spools import _spool
from tests.cable.wiring.test_cable_buoyancy import attached


@pytest.mark.simulator
def test_spools_tool():
    sim, _ = attached()
    spools = [_spool(ends=(0, 4), guides=[2]), _spool(ends=(1, 3), spool_end=1, winding=-1)]
    got = sim.tool('scene_cable_spools', spools=spools)
    expected = ops.locate('scene_cable_spools', 'host').load_cable_spools(spools, 5)
    for name in ('axis', 'winding', 'spool_end', 'length', 'min_length', 'max_length', 'pathadr', 'pathnum',
                 'pathnode'):
        equal(getattr(got, name), getattr(expected, name), err_msg=name)
    with pytest.raises(ValueError, match='integer IDs'):
        sim.tool('scene_cable_spools', spools=[_spool(ends=(0, 5))])
