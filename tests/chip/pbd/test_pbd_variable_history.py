"""pbd_variable_history on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.scheduling import test_pbd_variable_history as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
