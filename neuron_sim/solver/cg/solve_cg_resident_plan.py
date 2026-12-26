"""Lower the formal CG leaves to a G=1 resident plan, without executing LocalPlan."""

import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
from neuron_sim.runtime.resident_plan import Plan, Stage, Tensor
from neuron_sim.solver.cg.solve_cg.static import BINDING
from neuron_sim.solver.core.solver_common.static import cone_rows

OPERATOR = Operator(
    name="solve_cg_resident_plan",
    summary="Lower the CG solve leaves to a resident plan for one group.",
    reference=(),
    kernel=("build",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="resident",
)


def _auxiliary(model):
    ports = dict.fromkeys(('Ma', 'grad', 'history', 'gradold', 'Mgradold', 'searchold', 'direction'), 'qacc')
    ports.update(dict.fromkeys(('entry_active', 'next_active', 'committed', 'rounds'), Tensor((), nl.int32)))
    ports.update(dict.fromkeys(('cost', 'gauss', 'alpha', 'improvement'), Tensor(())))
    ports['Jaref'] = 'efc_force'
    if cones := len(cone_rows(model).slots):
        ports['fri'] = ports['u'] = Tensor((cones, 6))
        ports['dm'] = Tensor((cones,))
    return ports


def build(model, G=1):
    """Return a resident Plan. Unchanged diagnostics and empty fields stay in place."""
    if G != 1:
        raise ValueError('resident CG requires G=1')
    _, leaves = solve_cg._plan_and_leaves(model, G)
    auxiliary = _auxiliary(model)
    state = {name: name for name in BINDING.reads}
    inputs, values, workspace, stages = {}, {}, {}, []

    def append(leaf, index):
        reads = {port: state[port] for port in leaf.input_names}
        writes = {port: f'{port}_{index}' for port in leaf.output_names}
        for source in reads.values():
            if source not in values:
                inputs[source] = source
        for port, target in writes.items():
            values[target] = auxiliary.get(port, port)
            workspace[target] = f'{port}_{index % 2}'
        extra = {port: auxiliary[port] for port in (reads.keys() | writes.keys()) & auxiliary.keys()}
        stages.append(Stage(f'{leaf.segment}_{index}', leaf, reads, writes, auxiliary=extra))
        state.update(writes)

    append(leaves[0], 0)
    for leaf in leaves[1:]:
        if leaf.segment == 'cg_iteration':
            state.update(dict.fromkeys(('gradold', 'Mgradold', 'searchold'), state['history']))
            state['rounds'] = state['solver_niter']
            for index in range(1, model.opt.iterations + 1):
                append(leaf, index)
                state['entry_active'] = state['next_active']
        elif leaf.segment == 'cg_diagnostics':
            append(leaf, model.opt.iterations + 1)
        else:
            raise ValueError(f'unexpected CG leaf: {leaf.segment}')

    outputs = {port: state[port] for port in BINDING.writes if state.get(port) in values}
    for target in outputs.values():
        del workspace[target]
    return Plan(inputs, values, tuple(stages), outputs, workspace)
