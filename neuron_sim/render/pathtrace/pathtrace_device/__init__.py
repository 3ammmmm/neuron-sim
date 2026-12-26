"""Lane layout and device-resident buffers of the resident path tracing loop."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name='pathtrace_device',
    summary='Lay path-traced rays out in 128-lane tiles per environment and keep their buffers on the device '
            'between kernel launches.',
    reference=(),
    kernel=('Residency',),
    static=('LANES', 'Lanes'),
    host=(),
    status='reference',
    internal=True,
)
