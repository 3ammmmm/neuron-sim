from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.solver.postconstraint.postconstraint_contact_wrench.reference import postconstraint_contact_wrench
from tests.support.segment_chip_measure import harness_path, metrics, mjref, segments

pytestmark = pytest.mark.chip

XML = '''<mujoco>
  <option cone="{cone}"/>
  <custom><numeric name="max_contact_points" data="2"/></custom>
  <default><geom contype="0" conaffinity="0"/><pair friction=".75 .625 .125 .0625 .03125"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 .125"/>
    <body><freejoint/><geom name="a" size=".125" mass="1"/></body>
    <body><freejoint/><geom name="b" size=".125" mass="2"/></body>
    <body><freejoint/><geom name="c" size=".125" mass="1.5"/></body>
  </worldbody>
  <contact>
    <pair geom1="floor" geom2="a" condim="3"/>
    <pair geom1="floor" geom2="b" condim="3" friction=".5 .375 .125 .0625 .03125"/>
    <pair geom1="floor" geom2="c" condim="3"/>
    <pair geom1="a" geom2="b" condim="6"/>
    <pair geom1="b" geom2="c" condim="4"/>
    <pair geom1="a" geom2="c" condim="1"/>
  </contact>
</mujoco>'''
FRAMES = {
    'full': (5, 7, 10, 12, 6, 11),
    'swap': (7, 5, 10, 12, 6, 11),
    'leave_a': (10, 5, 11, 12, 6, 11),
    'enter_c': (10, 6, 4, 12, 6, 11),
    'leave_ab': (12, 6, 5, 24, 33, 7),
    'return_ab': (6, 10, 5, 12, 22, 6),
    'tie': (6, 6, 10, 12, 5, 8),
    'empty': (20, 21, 22, 30, 60, 0),
    'return_all': (5, 7, 10, 12, 6, 11),
}
CONES = ('pyramidal', 'elliptic')


def inputs(source, model, dtype, names):
    states = []
    for name in names:
        first, second, third, offset, right, lateral = FRAMES[name]
        state = mujoco.MjData(source)
        positions = [[0, 0, first], [offset, 2, second], [right, lateral, third]]
        state.qpos.reshape(3, 7)[:, :3] = np.asarray(positions, dtype=dtype) / 64
        state.qvel[:] = np.asarray([.3, -.2, -.4, 1, 2, 3, -.5, .1, -.3, -2, 4, 1, .2, .6, -.1, 3, -1, 2], dtype)
        mujoco.mj_kinematics(source, state)
        states.append(state)
    data = loader.put_data(source, states, model, dtype)
    for lane, state in enumerate(states):
        mujoco.mj_forward(source, state)
        np.testing.assert_array_equal(state.geom_xpos, data.geom_xpos[lane])
        np.testing.assert_array_equal(state.geom_xmat, data.geom_xmat[lane].reshape(-1, 9))
        state.efc_force[:] = state.efc_force.astype(dtype)
        state.contact.friction[:] = state.contact.friction.astype(dtype)
        mujoco.mj_rnePostConstraint(source, state)
    return data, states


@harness_path()
def match_sources(source, model, states, got, dtype):
    expected = [mjref.contacts(source, state) for state in states]
    replay = [metrics.replay32_source(source, state.geom_xpos, state.geom_xmat, ref)
              for state, ref in zip(states, expected, strict=True)] if dtype == np.float32 else None
    key = segments.tolerance_key(segments.get('contact_assemble'), mjm=source)
    match = metrics.match_contacts(source, expected, got, key, metrics.Tolerances.load(), np.dtype(dtype).name,
                                   dtype, params=True, replay=replay)
    for result in match.results:
        assert result.ok, result.line()
    layout = make_contact_layout(model)
    assert layout.ncand == layout.npair == 6 and layout.ncon_max == 5
    np.testing.assert_array_equal(got['flags'], 0)
    np.testing.assert_array_equal(got['overflow_count'], 0)
    for lane, state in enumerate(states):
        candidates = got['contact_cand'][lane]
        live = candidates >= 0
        np.testing.assert_array_equal(live, got['contact_dist'][lane] < got['contact_includemargin'][lane])
        np.testing.assert_array_equal(candidates[~live], -1)
        np.testing.assert_array_equal(got['contact_dim'][lane], layout.contact_dim)
        assert live.sum() == got['ncon'][lane] == state.ncon
        selected = candidates[live]
        valid = got['pair_hit'][lane].astype(bool) & (got['cand_dist'][lane] < 0)
        np.testing.assert_array_equal(np.sort(selected), np.flatnonzero(valid))
        np.testing.assert_array_equal(layout.pair_geom[selected], got['contact_geom'][lane, live])
        for field in ('pos', 'dist', 'frame'):
            np.testing.assert_array_equal(got['contact_' + field][lane, live], got['cand_' + field][lane, selected])
        mapping = match.slot_to_mj[lane]
        assert set(mapping) == set(np.flatnonzero(live)) and sorted(mapping.values()) == list(range(state.ncon))
        planes = [mapping[slot] for slot in sorted(mapping) if state.contact[mapping[slot]].dim == 3]
        if dtype == np.float64 or len(set(state.contact.dist[planes])) == len(planes):
            assert planes == sorted(planes, key=lambda index: (state.contact[index].dist, index))
    return match.slot_to_mj


def row_inputs(source, model, states, got, mappings, dtype):
    layout = make_constraint_layout(model)
    addresses = np.full_like(got['contact_cand'], -1)
    packed = np.zeros((len(states), layout.nefc_max), dtype)
    fixed = np.zeros_like(packed)
    active = np.zeros_like(fixed, dtype=bool)
    for lane, (state, mapping) in enumerate(zip(states, mappings, strict=True)):
        cursor = 0
        for slot, index in sorted(mapping.items()):
            contact = state.contact[index]
            np.testing.assert_array_equal(contact.geom, got['contact_geom'][lane, slot])
            dim = int(contact.dim)
            assert dim == got['contact_dim'][lane, slot]
            width = 2 * (dim - 1) if dim > 1 and mujoco.mj_isPyramidal(source) else dim
            start = contact.efc_address
            rows = np.flatnonzero(state.efc_id == index)
            assert start >= 0 and len(rows) == width
            np.testing.assert_array_equal(rows, np.arange(start, start + width))
            base = layout.contact_efc_address[slot]
            target = slice(base, base + width)
            np.testing.assert_array_equal(layout.efc_id[target], slot)
            np.testing.assert_array_equal(layout.efc_type[target], state.efc_type[rows])
            assert not active[lane, target].any()
            active[lane, target] = True
            fixed[lane, target] = state.efc_force[rows]
            addresses[lane, slot] = cursor
            packed[lane, cursor:cursor + width] = state.efc_force[rows]
            cursor += width
        assert cursor == state.nefc == active[lane].sum()
        widths = np.array([np.count_nonzero(state.efc_id == mapping[slot]) if slot in mapping else 0
                           for slot in range(layout.contact_efc_address.size)])
        np.testing.assert_array_equal(addresses[lane], np.where(widths, widths.cumsum() - widths, -1))
    return SimpleNamespace(nenv=len(states), **got, efc_address=addresses, efc_force=packed, efc_active=active,
                           subtree_com=np.stack([state.subtree_com for state in states]).astype(dtype)), fixed


def leaf(model, kernel, ports, size, launches):
    from neuron_sim.runtime import device as _device

    output, = kernel.writes
    device = _device.DeviceData(ports.nenv, np.float32, {}, {name: [] for name in kernel.reads}, {})
    for batch in kernel.batches(ports):
        for name, array in zip(kernel.reads, batch, strict=True):
            device.tensors[name].append(_device._upload_batch(array, name, None))
    device.fields[output] = ((size, 6), np.dtype(np.float32))
    device.tensors[output] = [None] * ((ports.nenv + 127) // 128)
    _device._launch(model, device, kernel, launches)
    return _device.read_field(device, output)


def force_result(source, state, mapping, local):
    slots = sorted(mapping)
    ids = [mapping[slot] for slot in slots]
    for index in ids:
        force = np.empty(6)
        mujoco.mj_contactForce(source, state, index, force)
        np.testing.assert_array_equal(force, metrics.contact_force_terms(source, state, index)[0])
    return metrics.check_contact_force(source, state, local[slots], local.dtype.name, ids=ids)


def compact(model, data, plan, launches, sequential):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    if not sequential:
        view = _testing.resident_view(model, data)
        for kernel in plan.steps:
            _device._launch(model, view._data, kernel, launches)
        return view.read(*plan.writes)
    view = _testing.resident_view(model, loader.make_data(model, 1, np.float32))
    frames = []
    for lane in range(data.nenv):
        for name in ('geom_xpos', 'geom_xmat'):
            _device.write(view._data, name, [0], getattr(data, name)[lane:lane + 1], view._recorder)
        for kernel in plan.steps:
            _device._launch(model, view._data, kernel, launches)
        frames.append(view.read(*plan.writes))
    return {name: np.concatenate([frame[name] for frame in frames]) for name in plan.writes}


def run(cone, dtype, names):
    from neuron_sim.contact.core import contact_body_wrench as _contact_body_wrench
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
    from neuron_sim.sensors.contact import first_contact_wrench as gate_first_contact_wrench

    source = mujoco.MjModel.from_xml_string(XML.format(cone=cone))
    model = loader.put_model(source)
    data, states = inputs(source, model, dtype, names)
    launches, regions = [], []
    if dtype == np.float32:
        plan = contact_assemble.build(model)
        regions = [region for kernel in plan.steps for region in kernel.regions]
        assert regions == ['broadphase', 'narrowphase_plane_sphere', 'narrowphase_sphere_sphere', 'contact_compact']
        sequential = names == list(FRAMES)
        got = compact(model, data, plan, launches, sequential)
    else:
        result = launcher.run_segment(model, data, 'contact_assemble', device='reference')
        got = {name: getattr(result, name) for name in contact_assemble.BINDING.writes}
    mappings = match_sources(source, model, states, got, dtype)
    ports, fixed = row_inputs(source, model, states, got, mappings, dtype)
    if dtype == np.float32:
        decoder = gate_first_contact_wrench.build(model)
        ports.local_force = leaf(model, decoder, ports, ports.contact_dim.shape[1], launches)
        world = leaf(model, _contact_body_wrench.build(model), ports, model.nbody, launches)
    else:
        ports.efc_force = fixed
        ports.local_force = contact_force(model, ports)
        world = postconstraint_contact_wrench(model, ports, ports.local_force)
    np.testing.assert_array_equal(ports.local_force[ports.contact_cand < 0], 0)
    errors = []
    for lane, state in enumerate(states):
        result = force_result(source, state, mappings[lane], ports.local_force[lane])
        assert result.ok, result.line()
        errors.append(result.err)
    reference = np.stack([state.cfrc_ext for state in states])
    testing.assert_fields({'cfrc_ext': world}, {'cfrc_ext': reference}, 'rne_postconstraint', dtype=dtype)
    np.testing.assert_array_equal(np.sign(world), np.sign(reference))
    faults = {}
    if dtype == np.float32 and sequential:
        lane = names.index('swap')
        planes = np.flatnonzero(ports.contact_dim[lane] == 3)
        first, second = planes
        assert ports.contact_cand[lane, first] == ports.contact_cand[lane - 1, second]
        probes = [('swapped_neighbor', 'efc_address', lane, first, ports.efc_address[lane - 1, second]),
                  ('stale_after_exit', 'efc_address', lane + 1, -2, ports.efc_address[lane, -2]),
                  ('wrong_dim', 'contact_dim', lane, -1, 4)]
        for fault, field, lane, slot, wrong in probes:
            altered = getattr(ports, field).copy()
            assert altered[lane, slot] != wrong
            altered[lane, slot] = wrong
            bad = SimpleNamespace(**(vars(ports) | {field: altered}))
            decoded = leaf(model, decoder, bad, ports.contact_dim.shape[1], launches)
            changed = np.any(decoded != ports.local_force, axis=-1)
            expected = np.zeros_like(changed)
            expected[lane, slot] = True
            np.testing.assert_array_equal(changed, expected)
            result = force_result(source, states[lane], mappings[lane], decoded[lane])
            assert not result.ok and result.err > result.tol
            faults[fault] = result.err
    assert all(event['executed'] == 'chip' and event['seconds'] > 0 for event in launches)
    if dtype == np.float32:
        batches = [min(128, len(names) - start) for start in range(0, len(names), 128)]
        assembly = [1] * len(names) if sequential else batches
        assert [event['nenv'] for event in launches] == assembly * len(plan.steps) + batches * (2 + len(faults))
    return dict(cone=cone, dtype=np.dtype(dtype).name, frames=names, regions=regions, launches=launches,
                sources=ports.contact_cand.tolist(), dims=ports.contact_dim[0].tolist(),
                packed_addresses=ports.efc_address.tolist(),
                fixed_starts=make_constraint_layout(model).contact_efc_address.tolist(),
                c_addresses=[state.contact.efc_address.tolist() for state in states],
                c_ids=[[mapping.get(slot, -1) for slot in range(ports.contact_dim.shape[1])] for mapping in mappings],
                force_error=max(errors), world_max_abs=float(np.abs(world - reference).max()), faults=faults), ports


@pytest.fixture(scope='module', params=CONES)
def sequence(request):
    return run(request.param, np.float32, list(FRAMES))


def test_reorder_and_reentry(sequence):
    report, ports = sequence
    np.testing.assert_array_equal(ports.ncon, [5, 5, 4, 5, 3, 4, 5, 0, 5])
    np.testing.assert_array_equal(ports.contact_cand[0, 1:3], ports.contact_cand[1, 2:0:-1])
    assert ports.contact_cand[2, 2] == -1 and ports.contact_cand[3, 1] not in ports.contact_cand[0]
    assert ports.contact_cand[4, -1] == -1 and ports.contact_cand[5, -1] == ports.contact_cand[0, -1]
    assert ports.efc_address[2, -1] < ports.efc_address[1, -1]
    np.testing.assert_array_equal(ports.local_force[0], ports.local_force[-1])
    assert report['dims'] == [1, 3, 3, 4, 6]
    assert np.all(np.any(ports.local_force[:, :, 0] > 0, axis=0))
    assert np.all(np.any(ports.local_force[:, -1] != 0, axis=0))


@pytest.mark.parametrize('fault', ['swapped_neighbor', 'stale_after_exit', 'wrong_dim'])
def test_reject_wrong_interpretation(sequence, fault):
    assert sequence[0]['faults'][fault] > metrics.contact_force_tol('float32')


@pytest.mark.parametrize('cone', CONES)
def test_double(cone):
    run(cone, np.float64, list(FRAMES))


@pytest.mark.parametrize('size', [1, 129])
def test_batch(size):
    names = (list(FRAMES) * size)[:size]
    run('elliptic', np.float32, names)
