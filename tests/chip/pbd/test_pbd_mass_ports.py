"""pbd_mass_ports on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.boundary import test_pbd_mass_ports as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
