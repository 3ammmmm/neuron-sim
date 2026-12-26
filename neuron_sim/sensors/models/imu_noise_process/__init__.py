"""Six-axis IMU readings with white noise and a random-walk bias from supplied samples."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="imu_noise_process",
    summary="Advance six-axis IMU readings and bias history over one interval from supplied standard samples.",
    reference=("ImuNoiseResult", "imu_noise_process"),
    kernel=("build", "BINDING", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
