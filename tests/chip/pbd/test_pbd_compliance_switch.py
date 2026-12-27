"""pbd_compliance_switch on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.scheduling import test_pbd_compliance_switch as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
