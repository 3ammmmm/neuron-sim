"""pbd_dynamic_topology on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.scheduling import test_pbd_dynamic_topology as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
