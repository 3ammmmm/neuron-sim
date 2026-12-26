"""The trainium pbd-rigid program holds a diverged environment, and ``diverged()`` reads its state.

The hold leaf of ``pbd_rigid_resident.build_resident`` runs one launch in the NKI simulator. A batch of 128 rows
holds a finite row 0, rows with a NaN or an Inf in one input (some on padding, which does not count), and copies of
row 0 after them. A held row's enable flag reads 0, so the exchange and the handoff step it as a disabled row. The
load outputs of a held and of a disabled row read zero; every row that steps passes through with the same bits. The
clear leaves then show the other outputs of a held or a disabled row as a disabled row of the host step does (zero,
-1 for ``pr_claimed_slot``); its node state and its PBD histories keep their committed bits. A disabled row drops
its link history (``pr_old`` zero), as on cpu; a held row keeps it. The claimed slots start at -1, as on cpu.
``pbd_rigid_step.diverged`` applies the same rule to the program's ``pr_*`` state on the host.
"""

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.coupling.pbd_rigid import pbd_rigid_step

ROWS = 128
PARTICLES, EDGES, LINKS, WIDTH = 3, 2, 2, 2
# the columns of a kept link record (pbd_rigid_step._kept_columns) for WIDTH nodes per link
WEIGHT, ANCHOR, COMPLIANCE, SOLVED, MULTIPLIER = 16, 22, 25, 26, 27
LOADS = dict(pr_link_impulse=(LINKS, 3), pr_link_angular_impulse=(LINKS, 3), pr_body_impulse=(1, 3),
             pr_angular_impulse=(1, 3), pr_load=(1, 6))


def _state(nenv, seed=0):
    """Finite resident state of ``nenv`` rows: one random row repeated, every node, slot and link valid."""
    rng = np.random.default_rng(seed)

    def real(*shape):
        return np.tile(rng.uniform(-1, 1, shape).astype(np.float32), (nenv, *(1,) * len(shape)))

    old = real(LINKS, 20 + 5 * WIDTH)
    old[..., :12] = rng.integers(0, 2**16, 12)
    old[..., SOLVED] = 1.
    return dict(pr_valid=np.ones((nenv, PARTICLES, 1), np.int32), pr_position=real(PARTICLES, 3),
                pr_velocity=real(PARTICLES, 3), pr_inv_mass=real(PARTICLES, 1),
                pr_distance_old_valid=np.ones((nenv, EDGES, 1), np.int32),
                pr_distance_old_multiplier=real(EDGES, 1), pr_old=old)


def _poison(state):
    """Poison rows 1-12 of ``state`` in place; returns the rows that diverged (the others hold a NaN or an Inf on
    padding only)."""
    state['pr_valid'][1, 2] = 0
    state['pr_position'][1, 2, 0] = np.nan
    state['pr_velocity'][2, 0, 1] = np.nan
    state['pr_inv_mass'][3, 1, 0] = np.inf
    state['pr_distance_old_valid'][4, 1] = 0
    state['pr_distance_old_multiplier'][4, 1, 0] = np.nan
    state['pr_distance_old_multiplier'][5, 0, 0] = -np.inf
    state['pr_old'][6, 1, WEIGHT] = np.nan
    state['pr_old'][7, 0, ANCHOR + 2] = np.inf
    state['pr_old'][8, 1, COMPLIANCE] = np.nan
    state['pr_old'][9, 0, MULTIPLIER + 1] = np.nan
    state['pr_old'][10, 1, SOLVED] = 0.
    state['pr_old'][10, 1, MULTIPLIER] = np.nan
    # a NaN solved flag does not keep its link
    state['pr_old'][11, 0, SOLVED] = np.nan
    state['pr_old'][11, 0, WEIGHT] = np.nan
    state['pr_position'][12, 0, 2] = -np.inf
    bad = np.zeros(len(state['pr_valid']), bool)
    bad[[2, 3, 5, 6, 7, 8, 9, 12]] = True
    return bad


def test_kept_columns_follow_the_snapshot_layout():
    # the record layout lives on the host (pbd_rigid_step), so diverged() reads it without the toolchain
    columns, solved = pbd_rigid_step._kept_columns(WIDTH)
    assert solved == SOLVED
    assert columns == (WEIGHT, WEIGHT + 5, ANCHOR, ANCHOR + 1, ANCHOR + 2, COMPLIANCE, MULTIPLIER, MULTIPLIER + 1,
                       MULTIPLIER + 2)


def test_diverged_reads_the_trainium_state():
    state = _state(14)
    bad = _poison(state)
    equal(pbd_rigid_step.diverged(state), bad)
    # the pr_ fields as the trainium link state gives them, extra fields included
    state['pr_enabled'] = np.ones((14, 1, 1), np.int32)
    equal(pbd_rigid_step.diverged(state), bad)
    clean = _state(3)
    assert not pbd_rigid_step.diverged(clean).any()


def _specs():
    from neuron_sim.runtime.resident_plan import Tensor

    state = _state(1)
    specs = {name: Tensor(value.shape[1:], value.dtype) for name, value in state.items()}
    specs['pr_enabled'] = Tensor((1, 1), np.int32)
    specs.update({name: Tensor(shape) for name, shape in LOADS.items()})
    return specs


def _run(kernel, values):
    from tests.support.kernel_contract_checks import simulator_only

    args = [np.ascontiguousarray(values[name], dtype).reshape(shape)
            for name, shape, dtype in zip(kernel.reads, kernel.shapes, kernel.dtypes, strict=True)]
    with simulator_only():
        outputs = kernel.simulate_batch(*args)
    outputs = outputs if isinstance(outputs, tuple) else (outputs,)
    return {name: np.asarray(value).reshape(ROWS, -1) for name, value in zip(kernel.writes, outputs, strict=True)}


def _bits(value):
    return np.asarray(value).view(np.uint32)


@pytest.mark.simulator
def test_hold_leaf_holds_an_enabled_row_whose_state_is_not_finite():
    from neuron_sim.coupling.pbd_rigid import pbd_rigid_resident as resident

    leaf = resident._hold(_specs())
    assert leaf.segment == 'pbd_rigid_hold'
    assert leaf.writes == ('held_enabled', *('held_' + name for name in LOADS))
    rng = np.random.default_rng(3)
    values = _state(ROWS)
    bad = _poison(values)
    values['pr_enabled'] = np.ones((ROWS, 1), np.int32)
    values['qpos'] = np.tile(rng.uniform(-1, 1, 7).astype(np.float32), (ROWS, 1))
    values['qvel'] = np.tile(rng.uniform(-1, 1, 6).astype(np.float32), (ROWS, 1))
    values.update({name: np.tile(rng.uniform(-1, 1, int(np.prod(shape))).astype(np.float32), (ROWS, 1))
                   for name, shape in LOADS.items()})
    # a body pose or velocity that is not finite holds the row too; a disabled row is never held, but shows no load
    values['qpos'][13, 3] = np.nan
    values['qvel'][14, 5] = np.inf
    values['pr_velocity'][15, 0, 0] = np.nan
    values['pr_enabled'][15] = 0
    values['pr_enabled'][16] = 0
    # a non-finite old load does not hold a row that steps and passes through
    values['pr_load'][17, 2] = np.nan
    held = bad.copy()
    held[[13, 14]] = True
    enabled = np.ones(ROWS, bool)
    enabled[[15, 16]] = False
    actual = _run(leaf, values)
    stepping = enabled & ~held
    equal(actual['held_enabled'][:, 0], np.where(stepping, 1, 0))
    # a held and a disabled row both commit zero loads, as cpu shows none in either
    for name in LOADS:
        result = actual['held_' + name]
        equal(result[~stepping], 0., err_msg=name)
        equal(_bits(result[stepping]), _bits(values[name].reshape(ROWS, -1)[stepping]), err_msg=name)
    # the host rule over the same state names the same rows, the body pose aside
    host = {name: value for name, value in values.items() if name.startswith('pr_')}
    equal(pbd_rigid_step.diverged(host) & enabled, bad & enabled)


@pytest.mark.simulator
def test_build_resident_steps_a_held_row_as_a_disabled_one():
    from neuron_sim.coupling.pbd_rigid import pbd_rigid_ports
    from neuron_sim.coupling.pbd_rigid import pbd_rigid_resident as resident
    from neuron_sim.ops import adapters
    from neuron_sim.pbd.core import pbd_step_state
    from neuron_sim.runtime import loader, step_extension
    from tests.support.cases import pbd_rigid_sequence as sequence

    # the frame the resident chip case starts from (tests/chip/coupling/test_pbd_rigid_ports.py)
    data = sequence.inputs(7, 0)
    data['reset'].fill(0)
    edges, joint = sequence.topology(data, 0)
    topology = pbd_step_state.Plan(joint['node_id'], edges['endpoints'], mode='frame',
                                   iterations=edges['iterations'], warm_start=True)
    distance = tuple(edges[key] for key in ('constraint_id', 'rest_length', 'compliance', 'constraint_valid'))
    current = pbd_step_state.bind(topology, edges['timestep'], data['position'], data['velocity'],
                                  edges['acceleration'], edges['inv_mass'], edges['valid'], {'distance': distance})
    fields = {key: joint[key] for key in ('rigid_id', 'iterations', 'body_inv_mass', 'inv_inertia', 'body_valid',
                                        'link_id', 'generation', 'weights', 'local_anchor', 'compliance',
                                        'constraint_valid')}
    ports = pbd_rigid_ports.bind_joint(current, data['position'], xpos=data['xpos'], xquat=data['xquat'],
                                       predicted_xpos=data['xpos'], predicted_xquat=data['xquat'],
                                       link_nodes=joint['node_id'][joint['bindings']],
                                       link_bodies=joint['rigid_id'][joint['body_id']], **fields)
    item, _ = pbd_rigid_step.resident_extension(current, ports, data['selected'][:, 0].astype(bool))
    model = step_extension.with_extensions(loader.put_model(mujoco.MjModel.from_xml_string(sequence.SOURCE)), item)
    plan = resident.build_resident(model)
    stages = {stage.name: stage for stage in plan.steps}
    child = next(entry.runner for entry in step_extension.declarations(model) if entry.binding == resident.BINDING)
    cleared = resident._cleared(child.plan.outputs)
    chunks = -(-len(cleared) // resident._CLEAR_CHUNK)
    # one clear leaf per chunk of cleared outputs, then one for the link history a disabled row drops
    assert list(stages) == ['predict', 'pose', 'predicted_pose', 'hold', 'exchange', 'handoff',
                            *(f'clear_{index}' for index in range(chunks + 1))]
    hold = stages['hold']
    assert hold.target.segment == 'pbd_rigid_hold'
    # the hold reads the committed state and the body pose at the start of the step
    for port in hold.target.reads:
        assert hold.inputs[port] == port and port in plan.inputs, port
    exchange, handoff = stages['exchange'], stages['handoff']
    assert exchange.inputs['pr_enabled'] == handoff.inputs['pr_enabled'] == 'held_enabled'
    for name in LOADS:
        assert exchange.inputs[name] == 'held_' + name
        assert plan.outputs[name] == 'next_' + name
    assert handoff.inputs['qpos'] == stages['predict'].outputs['qpos']
    # the outputs the next step does not read back go through a clear leaf in every row that does not step; the
    # link history goes through one in a disabled row; the node state, the PBD histories and the load outputs
    # (already zero) leave the exchange with their committed bits
    assert 'pr_claimed_slot' in cleared and 'pr_xquat' in cleared and 'pr_old' not in cleared
    for name in child.plan.outputs:
        if name in cleared or name in resident._DROPPED:
            assert plan.outputs[name] == 'clear_' + name, name
        else:
            assert plan.outputs[name] == 'next_' + name, name
            assert (name in resident._KEPT or name in LOADS or name.startswith('pr_distance_old_')), name
    for index in range(chunks + 1):
        stage = stages[f'clear_{index}']
        assert stage.target.segment == 'pbd_rigid_clear'
        assert stage.inputs['clear_keep'] == ('held_enabled' if index < chunks else 'pr_enabled'), index
        for port, value in stage.inputs.items():
            if port.startswith('clear_in'):
                assert value.startswith('next_'), port
    assert stages[f'clear_{chunks}'].inputs['clear_in0'] == 'next_pr_old'
    # the claimed slots start and reset at -1 (no slot), as on cpu; the distance history timestep at 1
    zeros = {spec.name: spec.zero for spec in item.runner.extension.state}
    assert zeros['pr_claimed_slot'] == zeros['pr_distance_claimed_slot'] == -1
    assert zeros['pr_distance_old_timestep'] == 1 and zeros['pr_multiplier'] == zeros['pr_old'] == 0
    # the plan expands on the host with every input and output typed
    program, owner = adapters.resident_program(model, plan, item.binding)
    assert owner is not None and owner.binding == item.binding
    assert any(step.kernel.segment == 'pbd_rigid_hold' for step in program.steps)
    assert any(step.kernel.segment == 'pbd_rigid_clear' for step in program.steps)


@pytest.mark.simulator
def test_cleared_outputs_are_those_the_next_step_does_not_read():
    # _cleared belongs to the trainium program builder, a module of NKI kernels: it imports nki
    from neuron_sim.coupling.pbd_rigid import pbd_rigid_resident as resident

    names = ('pr_position', 'pr_velocity', 'pr_old', 'pr_distance_old_multiplier', 'pr_distance_old_valid',
             'pr_distance_claimed_slot', 'pr_distance_initial_multiplier', 'pr_distance_predicted_position',
             'pr_distance_projected_position', 'pr_claimed_slot', 'pr_multiplier', 'pr_solved', 'pr_xpos',
             'pr_xquat', 'pr_response_0', 'pr_no_response_1', *LOADS)
    assert resident._cleared(names) == ('pr_distance_projected_position', 'pr_claimed_slot', 'pr_multiplier',
                                        'pr_solved', 'pr_xpos', 'pr_xquat', 'pr_response_0', 'pr_no_response_1')


@pytest.mark.simulator
def test_clear_leaf_sets_the_rows_its_flag_names():
    from neuron_sim.coupling.pbd_rigid import pbd_rigid_resident as resident
    from neuron_sim.runtime.resident_plan import Tensor

    tensors = (Tensor((LINKS, 1)), Tensor((LINKS, 3)), Tensor((LINKS, 1), np.int32), Tensor((1, 4)))
    defaults = (-1, 0, 0, 0)
    leaf = resident._clear(tensors, defaults)
    assert leaf.segment == 'pbd_rigid_clear'
    assert leaf.reads == ('clear_keep', *(f'clear_in{index}' for index in range(len(tensors))))
    rng = np.random.default_rng(5)
    values = {'clear_keep': np.ones((ROWS, 1), np.int32)}
    for index, tensor in enumerate(tensors):
        size = int(np.prod(tensor.shape))
        if tensor.dtype == np.int32:
            values[f'clear_in{index}'] = rng.integers(0, 2, (ROWS, size)).astype(np.int32)
        else:
            values[f'clear_in{index}'] = rng.uniform(-2, 2, (ROWS, size)).astype(np.float32)
    # rows whose flag is 0 (held or disabled rows) take the defaults, NaN included; the others pass through
    cleared = np.zeros(ROWS, bool)
    cleared[[1, 2, 3, 7]] = True
    values['clear_keep'][cleared] = 0
    values['clear_in1'][2, 1] = np.nan
    values['clear_in1'][3, 0] = np.nan
    values['clear_in1'][4, 2] = np.inf
    actual = _run(leaf, values)
    for index, default in enumerate(defaults):
        result, given = actual[f'clear_out{index}'], values[f'clear_in{index}']
        equal(result[cleared], default, err_msg=str(index))
        equal(_bits(result[~cleared]), _bits(given[~cleared]), err_msg=str(index))
