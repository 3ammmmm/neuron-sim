"""sph_surface_evaporation on Trainium: the simulator kernel cases of tests/sph/transport/test_sph_surface_evaporation.py, launched on the chip.

Each case checks the downloaded outputs against the reference with the simulator case's own assertions and
tolerances; see tests/support/chip_cases.py.
"""

from tests.sph.transport import test_sph_surface_evaporation as simulator
from tests.support.chip_cases import cases

globals().update(cases(simulator))
