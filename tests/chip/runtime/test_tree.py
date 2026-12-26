from itertools import product
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.runtime import tree
from tests.support.segment_chip_measure import metrics

pytestmark = pytest.mark.chip

CASES = list(product((1, 128, 129), ('distinct', 'parent_only')))
TOLS = metrics.Tolerances.load().for_model('*')


def source_model(branch, distinct):
    offset = '-.22 .31 .17' if distinct else '.36 -.14 .23'
    tip = f"""<body name="tip" pos="{offset}" euler="12 -9 5">
        <joint axis="0 1 0" pos=".03 .01 -.02"/>
        <geom type="sphere" size=".08" mass="3" pos=".09 .04 -.06"/>
        <site pos=".14 -.02 .05"/>
    </body>"""
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco><worldbody>
      <body name="base" pos=".12 -.25 .15">
        <joint axis="0 0 1"/>
        <geom type="sphere" size=".12" mass="2"/>
        <body name="link" pos=".41 .16 -.12" euler="23 10 -17">
          <geom type="sphere" size=".1" mass="1" pos=".05 -.07 .03"/>
          {'' if branch else tip}
        </body>
        {tip if branch else ''}
      </body>
    </worldbody></mujoco>""")


def prepare(source, positions):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.core.com_pos import kernel as com_pos
    from neuron_sim.rigid.core.kinematics import kernel as kinematics

    FIELDS = kinematics.BINDING.writes + com_pos.BINDING.writes
    model = loader.put_model(source).cast(np.float32)
    data = loader.make_data(model, len(positions), np.float32)
    poison = {name: np.full_like(getattr(data, name), np.nan) for name in FIELDS}
    view = _testing.resident_view(model, data.replace(qpos=positions, **poison))
    frames = []
    for position in positions:
        frame = mujoco.MjData(source)
        frame.qpos[:] = position
        mujoco.mj_kinematics(source, frame)
        mujoco.mj_comPos(source, frame)
        frames.append(frame)
    reference = {name: np.stack([getattr(frame, name) for frame in frames]) for name in FIELDS}
    return view, reference


def check_tree(model, source):
    from neuron_sim.rigid.core.com_pos import kernel as com_pos
    from neuron_sim.rigid.core.kinematics import kernel as kinematics

    parents = source.body_parentid
    np.testing.assert_array_equal(model.body_parentid, parents)
    np.testing.assert_array_equal(model.body_subtreemass, source.body_subtreemass)
    depths = [0]
    for parent in parents[1:]:
        depths.append(depths[parent] + 1)
    levels = tree.body_levels(model)
    groups, _ = kinematics.tables(model)
    assert len(levels) == len(groups) == max(depths) + 1
    for depth, ids in enumerate(levels):
        np.testing.assert_array_equal(ids, np.flatnonzero(np.asarray(depths) == depth))
        seen = []
        for _, bodies, gathered, *_ in groups[depth]:
            np.testing.assert_array_equal(gathered, parents[bodies])
            seen.extend(bodies)
        np.testing.assert_array_equal(sorted(seen), ids[ids != 0])
    leaves = com_pos.leaves(model)
    np.testing.assert_array_equal(leaves, np.setdiff1d(np.arange(source.nbody), parents[1:]))
    joints_seen = []
    for kind, joints, bodies, roots, dofs in com_pos.tables(model):
        np.testing.assert_array_equal(source.jnt_type[joints], kind)
        np.testing.assert_array_equal(bodies, source.jnt_bodyid[joints])
        np.testing.assert_array_equal(roots, source.body_rootid[bodies])
        np.testing.assert_array_equal(dofs, source.jnt_dofadr[joints, None])
        joints_seen.extend(joints)
    np.testing.assert_array_equal(sorted(joints_seen), np.arange(source.njnt))
    return dict(parents=parents.tolist(), levels=[ids.tolist() for ids in levels], leaves=leaves.tolist())


def launch(model, state, module):
    segment = module.BINDING.segment
    assert launcher.run_segment(model, state, segment, device='trn') is state
    record = launcher.last_run()
    assert record['segment'] == segment and record['device'] == 'trn' and record['nenv'] == state.nenv
    assert record['execution'] == record['executed'] == 'chip' and record['uploads'] == record['bytes_in'] == 0
    events = record['launches']
    rows = [min(128, state.nenv - start) for start in range(0, state.nenv, 128)]
    assert [event['nenv'] for event in events] == rows
    kernel = module.build(model)
    for event in events:
        assert event['kernel'] == segment and event['executed'] == 'chip'
        assert event['instructions'] == kernel.instructions and event['sbuf_peak'] == kernel.sbuf_peak
        assert np.isfinite(event['seconds']) and event['seconds'] > 0
    return dict(segment=segment, rows=rows, seconds=[event['seconds'] for event in events],
                sbuf_peak=kernel.sbuf_peak, instructions=kernel.instructions)


def compare(module, name, actual, reference):
    floor, limit = TOLS.lookup(module.BINDING.segment, name, 'chip')
    return metrics.check_array(name, actual[name], reference[name], floor, limit, np.float32)


def run(label, source, view, reference):
    from neuron_sim.rigid.core.com_pos import kernel as com_pos
    from neuron_sim.rigid.core.kinematics import kernel as kinematics

    SEGMENTS = (kinematics, com_pos)
    FIELDS = kinematics.BINDING.writes + com_pos.BINDING.writes
    model = view._model
    topology = check_tree(model, source)
    launches = [launch(model, view._data, module) for module in SEGMENTS]
    actual = view.read(*FIELDS)
    errors = {}
    for module in SEGMENTS:
        for name in module.BINDING.writes:
            result = compare(module, name, actual, reference)
            assert result.ok, (label, result.line())
            errors[name] = result.err
    return actual, dict(label=label, tree=topology, launches=launches, errors=errors)


def reject_foreign_tables(source, view, reference, foreign):
    from neuron_sim.rigid.core.com_pos import kernel as com_pos
    from neuron_sim.rigid.core.kinematics import kernel as kinematics

    model = loader.put_model(source).cast(np.float32)
    records = []
    for module, table, field in ((com_pos, 'leaves', 'subtree_com'), (kinematics, 'tables', 'xpos')):
        wrong = getattr(module, table)(foreign)
        with patch.object(module, table, return_value=wrong) as injected:
            event = launch(model, view._data, module)
        injected.assert_called_once_with(model)
        result = compare(module, field, view.read(field), reference)
        assert not result.ok and result.kind == 'value' and np.isfinite(result.err) and result.err > result.tol
        records.append(dict(table=table, field=field, error=result.err, launch=event))
    return records


def exercise(size, mode):
    from neuron_sim.runtime import device as _device
    from neuron_sim.rigid.core.com_pos import kernel as com_pos
    from neuron_sim.rigid.core.kinematics import kernel as kinematics

    FIELDS = kinematics.BINDING.writes + com_pos.BINDING.writes
    assert TOLS.has_chip()
    distinct = mode == 'distinct'
    positions = np.random.default_rng(1435).uniform(.15, .85, (size, 2)).astype(np.float32)
    isolated_source = source_model(False, False)
    isolated, baseline = prepare(isolated_source, positions)
    expected, first = run('isolated_A', isolated_source, isolated, baseline)
    sources = {'A': source_model(False, False), 'B': source_model(True, distinct)}
    pair = {'A': prepare(sources['A'], positions), 'B': prepare(sources['B'], -positions if distinct else positions)}
    chain, branch = (pair[label][0] for label in 'AB')
    assert chain._data.fields == branch._data.fields and chain._data is not branch._data
    assert chain._model is not isolated._model and chain._model is not branch._model
    left, right = sources.values()
    assert (left.nbody, left.njnt, left.nq, left.nv) == (right.nbody, right.njnt, right.nq, right.nv)
    np.testing.assert_array_equal(left.body_parentid, [0, 0, 1, 2])
    np.testing.assert_array_equal(right.body_parentid, [0, 0, 1, 1])
    for name in ('body_quat', 'body_ipos', 'body_mass', 'body_inertia', 'jnt_bodyid', 'jnt_axis', 'jnt_pos', 'qpos0'):
        np.testing.assert_array_equal(getattr(left, name), getattr(right, name))
    assert np.array_equal(left.body_pos, right.body_pos) == (not distinct)
    assert np.array_equal(chain.read('qpos')['qpos'], branch.read('qpos')['qpos']) == (not distinct)
    steps = [first]
    owners = {}
    for label in 'ABA':
        view, reference = pair[label]
        if label in owners:
            resident = view.read(*FIELDS)
            for name, value in expected.items():
                np.testing.assert_array_equal(resident[name], value, err_msg=f'after B: {name}')
                _device.write(view._data, name, np.arange(size), np.full_like(value, np.nan), view._recorder)
        actual, step = run(label, sources[label], view, reference)
        steps.append(step)
        model = view._model
        cached = (tree.body_levels(model), kinematics.tables(model), com_pos.leaves(model), com_pos.tables(model),
                  kinematics.build(model), com_pos.build(model))
        if label in owners:
            assert all(old is new for old, new in zip(owners[label], cached, strict=True))
        owners[label] = cached
        if label == 'A':
            for name in FIELDS:
                np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)
        else:
            for module, name in ((kinematics, 'xpos'), (kinematics, 'xquat'), (com_pos, 'subtree_com')):
                mismatch = compare(module, name, actual, baseline)
                assert not mismatch.ok and mismatch.kind == 'value', name
    assert all(left is not right for left, right in zip(owners['A'], owners['B'], strict=True))
    rejected = [] if distinct else reject_foreign_tables(sources['A'], chain, pair['A'][1], branch._model)
    return dict(steps=steps, rejected=rejected)


def launches(case):
    for step in case['steps']:
        yield from step['launches']
    for rejection in case['rejected']:
        yield rejection['launch']


@pytest.mark.parametrize('size,mode', CASES)
def test_shared_tables(size, mode):
    case = exercise(size, mode)
    rows = [min(128, size - start) for start in range(0, size, 128)]
    records = list(launches(case))
    # Four kinematics + com_pos steps (isolated A, then A, B, A); two foreign-table launches when only parents differ.
    assert len(records) == 4 * 2 + (0 if mode == 'distinct' else 2)
    assert all(record['rows'] == rows for record in records)
