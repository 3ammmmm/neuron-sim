"""sph_pair_pressure_force on Trainium: the simulator kernel cases of tests/sph/core/test_sph_pair_pressure_force.py, launched on the chip.

Each case checks the downloaded outputs against the reference with the simulator case's own assertions and
tolerances; see tests/support/chip_cases.py.
"""

from tests.sph.core import test_sph_pair_pressure_force as simulator
from tests.support.chip_cases import cases

globals().update(cases(simulator))
