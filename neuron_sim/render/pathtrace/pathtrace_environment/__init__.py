"""Environment light of the path tracer: importance tables of an equirectangular image, sampling and evaluation."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name='pathtrace_environment',
    summary='Importance-sample the environment light (a constant colour or an equirectangular image) and evaluate '
            'its radiance and solid-angle pdf in given directions.',
    reference=('direction_of', 'uv_of', 'sample', 'evaluate'),
    kernel=('build', 'constants', 'emit_sample', 'emit_evaluate', 'execute_ops', 'sample', 'evaluate'),
    static=('SAMPLE', 'EVALUATE', 'MIN_ROWS', 'MIN_COLS', 'EnvironmentTable'),
    host=('table',),
    device_entry='sample',
    reference_entry='sample',
    entries=(('evaluate', 'evaluate',
              'Radiance and solid-angle pdf with which sampling would pick given directions of the environment.'),),
    status='reference',
    internal=True,
)
