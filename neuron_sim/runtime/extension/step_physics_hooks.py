"""Model-local adapters for existing physics bindings."""

from dataclasses import replace
from math import isfinite

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.runtime.plan import ACCELERATION, Implementation, StepExtension
from neuron_sim.rigid.core.body_override_com_pos import static as body_override_com_pos
from neuron_sim.contact.material.material_response_step import static as material_response_step
from neuron_sim.solver.tgs.tgs_integrated_solve import static as tgs_integrated_solve
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="step_physics_hooks",
    summary="Step extensions that adapt body override, material response, coupled acceleration and TGS.",
    reference=(),
    kernel=(),
    static=(),
    host=("body_override", "material_response", "COUPLED", "coupled_acceleration", "tgs"),
    device_entry=None,
    status="chip",
    internal=False,
)


def _body_run(model, data):
    from neuron_sim.rigid.core.body_override_com_pos.reference import run

    return run(model, data, {name: getattr(data, name) for name in body_override_com_pos.OVERRIDES})


def _body_build(model, G=1):
    from neuron_sim.rigid.core.body_override_com_pos.kernel import build

    return build(model, G)


def body_override(*, declare=True):
    binding = body_override_com_pos.BINDING
    fields = tuple(FieldSpec(name, ('nbody', *tail), 'real', 'pre_step', name)
                   for name, tail in zip(body_override_com_pos.OVERRIDES, ((), (3,), (3, 3)), strict=True))
    return StepExtension(binding, 'replace_com_pos', fields if declare else (),
                         implementation=Implementation(binding, _body_run, _body_build))


def _material_run(model, data):
    from neuron_sim.contact.material.material_response_step.reference import run

    return run(model, data)


def _material_build(model, G=1):
    from neuron_sim.contact.material.contact_material_dispatch import build

    return build(model, G)


def _response_run(model, data):
    from neuron_sim.contact.material.material_response_step.reference import apply_response

    return apply_response(model, data)


def _response_build(model, G=1):
    from neuron_sim.contact.material.contact_material_rows import build

    return build(model, G)


def material_response(rule='mean', *, declare=True):
    item = material_response_step.extension(rule)
    rows = material_response_step.RESPONSE
    return (replace(item, phase='material', state=item.state if declare else item.state[1:],
                    implementation=Implementation(item.binding, _material_run, _material_build)),
            StepExtension(rows, 'post_assembly', implementation=Implementation(rows, _response_run, _response_build)))


COUPLED = Binding('coupled_acceleration', (*ACCELERATION.reads, 'qfrc_coupling'),
                  ACCELERATION.writes, ACCELERATION.calls)


def _coupled_run(model, data):
    from neuron_sim.rigid.core.acceleration.reference import run

    return run(model, data.replace(qfrc_applied=data.qfrc_applied + data.qfrc_coupling))


def _coupled_build(model, G=1):
    from neuron_sim.runtime import resident_plan as _resident_plan
    from neuron_sim.rigid.core.acceleration import kernel as acceleration
    from neuron_sim.solver.tgs.tgs_resident_plan import _leaf

    if G != 1:
        raise ValueError('coupled acceleration requires G=1')

    def emit(context, data):
        context.fields['qfrc_applied'] = context.binary('add', data.qfrc_applied, data.qfrc_coupling)
        outputs = {name: context.temp(model.nv, 1) for name in COUPLED.writes}
        context.fields.update(outputs)
        acceleration.emit(context, model)
        return outputs

    return _leaf(model, COUPLED.segment, COUPLED.reads, emit,
                 {'qfrc_coupling': _resident_plan.Tensor((model.nv,))})


def coupled_acceleration():
    return StepExtension(COUPLED, 'replace_acceleration',
                         implementation=Implementation(COUPLED, _coupled_run, _coupled_build))


# Every form of the step's TGS solve starts the sweeps from the free velocity: the entry velocity plus the
# smooth forces of the frame, timestep * qacc_smooth (the acceleration segment writes it before solve_integrate).
def _tgs_run(model, data):
    from neuron_sim.solver.tgs.tgs_integrated_solve.reference import run

    free = data.dtype.type(model.opt.timestep) * data.qacc_smooth
    return run(model, data, **dict(model.stat['tgs.options']), **dict(model.stat['tgs.response']), free=free)


def _tgs_build(model, G=1):
    from neuron_sim.solver.tgs.tgs_integrated_solve.kernel import build

    return build(model, G, **dict(model.stat['tgs.options']), free=True)


def _tgs_resident(model, G=1):
    from neuron_sim.solver.tgs.tgs_resident_plan import build

    return build(model, G, **dict(model.stat['tgs.options']), **dict(model.stat['tgs.response']), free=True)


def tgs(*, substeps=1, iterations=1, restitution=0., threshold=0.):
    if any(type(count) is not int or count < 1 for count in (substeps, iterations)):
        raise ValueError('positive integer substeps and iterations required')
    if not isfinite(restitution) or not 0 <= restitution <= 1 or not isfinite(threshold) or threshold < 0:
        raise ValueError('expected restitution in [0, 1] and a nonnegative threshold')
    binding = tgs_integrated_solve.BINDING
    options = (('substeps', substeps), ('iterations', iterations))
    response = (('restitution', restitution), ('threshold', threshold))
    config = (('tgs.options', options), ('tgs.response', response))
    return StepExtension(binding, 'solve_integrate', static_config=config,
                         implementation=Implementation(binding, _tgs_run, _tgs_build, _tgs_resident, 'tgs.response'))
