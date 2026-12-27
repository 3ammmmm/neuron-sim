"""pbd_goal_motion on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.boundary import test_pbd_goal_motion as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
