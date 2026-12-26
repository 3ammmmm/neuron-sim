"""Force-stage member ``drive_reversal``: backlash and presliding friction on one transmission branch.

The input side moves at ``drive_reversal_input_vel`` (actuator coordinate; ``Options(initial=...)`` and
``Solver.write``), the output side is the actuator; their relative velocity advances the input-minus-output
``offset`` across the gap ``gap``. The law's actuator force is the command; the bristle friction of the
engaged flank is subtracted, tension at a unilateral flank is rejected, and the result replaces the
actuator force. Constants ``gap``, ``stiffness``, ``static_friction``, ``dynamic_friction``,
``stribeck_velocity``, ``viscous`` (per actuator). State ``offset``, ``side`` and ``displacement`` (fed back
on the next step; starting values with ``Options(initial=...)``), ``friction_force`` and ``dissipation``
(joules this step).
"""

from neuron_sim import ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.actuation.wiring.drive_presliding import check_friction
from neuron_sim.actuation.wiring.motor_current import parameters, timestep

STAGE = 'force'
READS = ()
CONSTANTS = ('gap', 'stiffness', 'static_friction', 'dynamic_friction', 'stribeck_velocity', 'viscous')
INPUTS = ('input_vel',)


def state(constants):
    return (('input_vel', ('nu',), 'real'), ('offset', ('nu',), 'real'), ('side', ('nu',), 'int'),
            ('displacement', ('nu',), 'real'), ('friction_force', ('nu',), 'real'), ('dissipation', ('nu',), 'real'))


def check(model, constants):
    """Refuse constants the insert cannot run with when the step is declared: the friction model as
    ``drive_presliding.check_friction``, and ``gap`` finite and nonnegative, scalar or per actuator."""
    check_friction('drive_reversal', constants, model.nu)
    chain.constant('drive_reversal', 'gap', constants['gap'], (model.nu,), nonnegative=True, env=False)


def apply(m, d, ctrl, force, state, **constants):
    command = force['actuator_force']
    dtype, nu = command.dtype, command.shape[1]
    model = parameters(dtype, (nu,), *(constants[name] for name in CONSTANTS))
    velocity = state['input_vel'] - d.actuator_velocity.astype(dtype, copy=False)
    result = ops.reference('drive_reversal')(
        state['offset'], velocity, command, state['side'], state['displacement'], timestep(m, dtype), *model,
        d.actuator_moment.astype(dtype, copy=False))
    return ({'actuator_force': result.actuator_force},
            {'offset': result.offset, 'side': result.side, 'displacement': result.displacement,
             'friction_force': result.friction_force, 'dissipation': result.dissipation})
