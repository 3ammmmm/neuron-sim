"""SPH split and merge requests that also transfer heat capacity, temperature and species."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_thermal_resample",
    summary="Apply SPH split and merge requests and transfer thermal and species fields on fixed slots.",
    reference=("sph_thermal_resample",),
    kernel=("build", "BINDING", "emit", "run", "sph_thermal_resample"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
