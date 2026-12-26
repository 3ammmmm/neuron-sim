"""Execute the actual resident leaf bindings, including physical slot reuse."""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.coupling.fem_rigid import fem_rigid_ports
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import static as exchange
from neuron_sim.fem.core import fem_step_state as fem
from neuron_sim.fem.core.fem_batch_state import reference as fem_batch_state
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import reference as fem_rigid_exchange
from neuron_sim.fem.core.fem_elastic_step.reference import fem_elastic_step
from neuron_sim.fem.core.fem_nodal_step.reference import fem_nodal_step
from neuron_sim.types import Model, Option
from tests.fem.core.test_fem_step_state import _case
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=('nki', pytest.param('trn2', marks=pytest.mark.compiled)))
def launch(request, monkeypatch, tmp_path):
    from nki import _config

    from tests.support.kernel_contract_checks import simulator_only

    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        tools = compiled.namespace()

    def run(kernel, args):
        assert 0 < kernel.sbuf_peak <= 212984
        if request.param == 'nki':
            with simulator_only():
                return kernel.simulate_batch(*args)
        folder = tmp_path / f'{len(list(tmp_path.iterdir()))}_{kernel.segment}'
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            path, result = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
        assert Path(path).stat().st_size > 0
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= 212984
        return result

    return run


def _scene(case, count):
    mesh, nodes = _case(count)
    sizes = {name: getattr(mesh, name) for name in ('nnode', 'ntet', 'nmaterial')}
    mesh = Model(Option(), sizes, {spec.name: getattr(mesh, spec.name) for spec in fem.MODEL_FIELDS}, {}, np.float32)
    points = np.array([[.25, .25, .25], [.25, -.25, -.25], [.5, 0, 0]], np.float32)
    arms = np.array([[.25, 0, .125], [-.25, .5, .125], [0, .125, -.25]], np.float32)
    size = 0 if case == 'empty' else 3
    model = fem_rigid_exchange.bind(mesh.reference, mesh.tets, points[:size], np.array([0, 1, 0])[:size],
                                    np.array([0, 0, 1])[:size], arms[:size], 2, node_id=mesh.node_id,
                                    element_id=mesh.element_id)
    model = fem_rigid_ports.bind(model, mesh, [50, 70], [50, 70])
    data = exchange.make_data(model, count)
    data.xpos[:] = [[.5, .25, -.125], [-.25, 0, .5]]
    data.xpos[:, 0, 1] += np.arange(count) / 512
    data.body_velocity[:] = [.125, -.25, .5]
    data.omega[:] = [-.25, .5, .75]
    data.xquat[:, 0] = [.5, .5, -.5, .5]
    data.stiffness.fill(2)
    data.damping.fill(.5)
    data.active.fill(True)
    data.active[1::3, :1] = False
    nodes.valid[:] = True
    if case == 'fixed':
        data.body_fixed[:, 0] = True
        nodes.fixed[:, 1] = True
    if case == 'shared':
        nodes.fixed[:] = False
    if case == 'history':
        nodes.valid[1::2, 1] = False
    return mesh, model, nodes, data


def _execute(plan, program, storage, arrays, launch):
    count = len(arrays['position'])
    batches = []
    for start in range(0, count, 128):
        rows = np.arange(start, start + 128)
        rows[rows >= count] = 0
        slots = storage.setdefault(start, {})
        for key, spec in plan.inputs.items():
            if key not in program.commits or key not in slots:
                slots[key] = arrays[key][rows].astype(spec.dtype)
        trace = {}
        for leaf in program.steps:
            kernel = leaf.kernel
            args = tuple(slots[program.slots.get(key, key)].reshape(shape)
                         for key, shape in zip(leaf.inputs.values(), kernel.shapes, strict=True))
            outputs = launch(kernel, args)
            for key, value in zip(leaf.outputs.values(), outputs, strict=True):
                spec = program.specs[key]
                assert value.dtype == spec.dtype
                slots[program.slots[key]] = value.reshape(128, *spec.shape)
                trace[key] = slots[program.slots[key]]
        trace.update({name: slots[program.slots[key]] for name, key in program.commits.items()})
        batches.append(trace)
    for slots in storage.values():
        for name, key in program.commits.items():
            slot = program.slots[key]
            slots[name], slots[slot] = slots[slot], slots.get(name)
    return {key: np.concatenate([batch[key] for batch in batches])[:count] for key in batches[0]}


def _reference(mesh, model, nodes, data, history):
    entry = fem_rigid_exchange.run(model, data.replace(position=nodes.position, velocity=nodes.velocity,
                                                       fixed=nodes.fixed))
    if history:
        batch = fem_batch_state.FemBatch(nodes.nenv, nodes.dtype, **fem.batch_fields(mesh, nodes))
        base = fem.batch_outputs(mesh, nodes, fem_batch_state.step(batch, fem.batch_dt(nodes)))
        local, external = base.element_force, entry.node_force
    else:
        base = fem.elastic_outputs(nodes, fem_elastic_step(**fem.elastic_inputs(mesh, nodes)))
        local, external = base.elastic_force + base.viscous_force, base.nodal_load + entry.node_force
    step = fem_nodal_step(mesh.tets, local, nodes.valid, external, base.inv_mass, nodes.fixed,
                          nodes.position, nodes.velocity, nodes.dt)
    end = base.replace(**step._asdict(), reaction=np.where(nodes.fixed[..., None], -step.total_force, 0))
    return entry, end


def _check(name, got, want):
    if want.dtype.kind != 'f' or not want.any():
        np.testing.assert_array_equal(got, want, err_msg=name)
        return 0.
    reference = want.astype(np.float64)
    ratio = abs(got - reference) / (16 * np.finfo(np.float32).eps * (1 + abs(reference)))
    assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
    return ratio.max()


@pytest.mark.simulator
@pytest.mark.parametrize('case,count,steps', [
    ('single', 1, 1), ('eccentric', 7, 2), ('shared', 5, 3), ('switch', 7, 3), ('fixed', 3, 2),
    ('empty', 7, 1), ('tail', 129, 1), ('continue', 129, 2), ('history', 3, 2),
])
def test_frame(launch, case, count, steps):
    from neuron_sim.coupling.fem_rigid import fem_rigid_resident as device

    mesh, model, nodes, data = _scene(case, count)
    history = case == 'history'
    plan = device.build(mesh, model, steps, history=history)
    program, storage = device.program(plan), {}
    assert not set(plan.inputs) & set(device.IMPULSES)
    assert not set(plan.outputs) & set(fem_rigid_ports.BODY_READS)
    assert [stage.target.segment for stage in plan.steps] == [
        'fem_rigid_exchange', 'fem_history_step' if history else 'fem_step_entry', 'fem_rigid_commit'] * steps
    for frame in range(2 if case in ('continue', 'history') else 1):
        errors = {}
        arrays = {name: getattr(nodes, name) for name in fem.BINDING.reads + fem.HISTORY + ('inv_mass',)}
        arrays.update({name: getattr(data, name) for name in fem_rigid_ports.BODY_READS + ('stiffness', 'damping')})
        for index in range(steps):
            arrays[f'dt_{index}'] = np.full_like(nodes.dt, (index + 1) / 128)
            enabled = not frame and (case != 'switch' or index == 1)
            arrays[f'active_{index}'] = data.active & enabled
        actual = _execute(plan, program, storage, arrays, launch)
        impulses = {}
        binding = fem.HISTORY_BINDING if history else fem.BINDING
        for index in range(steps):
            nodes = nodes.replace(dt=arrays[f'dt_{index}'])
            controls = data.replace(active=arrays[f'active_{index}'])
            entry, end = _reference(mesh, model, nodes, controls, history)
            for name in exchange.BINDING.writes:
                if getattr(entry, name).size:
                    key = f'exchange_{index}_{name}'
                    errors[key] = _check(key, actual[key], getattr(entry, name))
            for name, source in zip(('node_impulse', 'node_reaction_impulse', 'body_impulse', 'angular_impulse',
                                     'body_reaction_impulse', 'torque_reaction_impulse'),
                                    ('node_force', 'node_reaction', 'body_force', 'body_torque',
                                     'body_reaction', 'torque_reaction'), strict=True):
                increment = getattr(entry, source) * nodes.dt[:, :1, None]
                impulses[name] = impulses.get(name, 0) + increment
                key = f'commit_{index}_{name}'
                errors[key] = _check(key, actual[key], impulses[name])
            for name in set(binding.writes) | {'total_force', 'reaction'}:
                kind = 'commit' if name in (*fem.MOTION, 'total_force', 'reaction') else 'material'
                key = f'{kind}_{index}_{name}'
                errors[key] = _check(key, actual[key], getattr(end, name))
            for name in fem.MOTION:
                np.testing.assert_array_equal(actual[f'commit_{index}_{name}'][nodes.fixed].view(np.uint32),
                                              getattr(nodes, name)[nodes.fixed].view(np.uint32))
            nodes = end
        for name in plan.outputs:
            source = entry if name in exchange.BINDING.writes else nodes
            expected = impulses[name] if name in impulses else getattr(source, name)
            errors[name] = _check(name, actual[name], expected)
        if case == 'switch':
            assert np.any(actual['body_impulse']) and not np.any(actual['body_force'])
        if frame:
            assert not any(actual[name].any() for name in impulses)
        nodes = nodes.replace(**{name: actual[name] for name in fem.STATE if name in actual})
