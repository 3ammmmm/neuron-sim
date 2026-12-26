"""Small-strain J2 plasticity with linear isotropic hardening and node-owned MPM forces."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_deviatoric_plasticity",
    summary="Small-strain J2 return with linear isotropic hardening and node-owned MPM force reduction.",
    reference=("DeviatoricPlasticityResult", "mpm_deviatoric_plasticity"),
    kernel=("build", "BINDING", "emit", "execute_ops", "PlasticityKernel"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
