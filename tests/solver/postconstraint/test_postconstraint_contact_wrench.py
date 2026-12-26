"""Contact body wrenches checked against MuJoCo C, and contact-local inputs frozen and replayed in a child process.

References stay in the parent process.
"""

import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.layout_contact import make_contact_layout, slot_of_contact
from neuron_sim.runtime.loader import put_data, put_model
from neuron_sim.solver.postconstraint.postconstraint_contact_wrench.reference import postconstraint_contact_wrench
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from tests.support.fixtures import assert_fields, staged
from neuron_sim.contact.core.contact_force import contact_force

MODULE = 'tests.solver.postconstraint.test_postconstraint_contact_wrench'
SEGMENT = 'rne_postconstraint'
FIELDS = ('local_force', 'contact_frame', 'contact_pos', 'contact_geom', 'contact_cand', 'efc_active', 'subtree_com')


def replay(folder, nenv, backend, output):
    import nki

    from neuron_sim.contact.core import contact_body_wrench as _contact_body_wrench
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    model = put_model(mujoco.MjModel.from_binary_path(str(folder / 'model.mjb')))
    group = (nenv + 127) // 128
    kernel = _contact_body_wrench.build(model, group)
    assert kernel.reads == FIELDS and kernel.sbuf_peak <= _conv.CAPACITY
    args = []
    with np.load(folder / 'inputs.npz', allow_pickle=False) as packet:
        assert set(packet.files) == set(FIELDS)
        for name, dtype, shape in zip(kernel.reads, kernel.dtypes, kernel.shapes, strict=True):
            field = packet[name]
            assert 0 < nenv <= len(field) and field.dtype == dtype
            args.append(field[np.arange(128 * group) % nenv].reshape(shape))
    if backend == 'nki':
        with _testing.simulator_only():
            result = nki.simulate(kernel.function)(*args)
    elif backend == 'trn2':
        from tests.support.compiled import fresh

        compile_trn2 = fresh().compile_trn2
        neff, result = compile_trn2(kernel.function, *args, artifacts_dir=str(output.with_suffix('.compile')),
                                    simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        raise ValueError(backend)
    assert result.shape == (128, group, model.nbody, 6) and result.dtype == np.float32
    np.save(output, result.reshape(-1, model.nbody, 6)[:nenv])


def export(folder):
    scene = mujoco.MjModel.from_xml_string('''<mujoco><option cone="elliptic"/>
      <default><geom size=".25" mass="1" contype="0" conaffinity="0"/></default>
      <worldbody><geom name="floor" type="plane" size="4 4 .1"/>
        <body pos="1 0 .125"><freejoint/><geom/>
          <body pos="1 0 0"><joint/><geom name="tip"/></body></body>
        <body pos="2.375 0 .125"><freejoint/><geom name="ball"/></body></worldbody>
      <contact><pair geom1="tip" geom2="ball" condim="6"/>
        <pair geom1="floor" geom2="tip" condim="6"/></contact></mujoco>''')
    model = put_model(scene)
    states = []
    local = np.full((129, make_contact_layout(model).ncon_max, 6), np.nan, np.float32)
    for lane in range(len(local)):
        case = lane % 5
        state = mujoco.MjData(scene)
        if case == 4:
            state.qpos[2] += 2
        mujoco.mj_forward(scene, state)
        assert state.ncon == (0 if case == 4 else 2)
        for slot, contact in zip(slot_of_contact(scene, state, model), state.contact, strict=True):
            assert slot >= 0 and contact.efc_address >= 0 and contact.dim == 6
            moving_pair = scene.geom('floor').id not in contact.geom
            if moving_pair and case == 3:
                contact.geom[:] = contact.geom[::-1].copy()
            contact.frame[:] = (0, 1, 0, 0, 0, 1, 1, 0, 0)
            shift = int(moving_pair and case == 2)
            contact.pos[:] = (2.375 + shift, 0, .125 + shift)
            magnitude = 128 + lane // 5
            force = (0, magnitude, 0) if moving_pair and case == 1 else (magnitude, 0, 0)
            local[lane, slot] = (*force, 3, 0, magnitude)
            state.efc_force[contact.efc_address:contact.efc_address + 6] = local[lane, slot]
        mujoco.mj_rnePostConstraint(scene, state)
        states.append(state)
    data = put_data(scene, states, model, np.float32)
    folder.mkdir()
    mujoco.mj_saveModel(scene, str(folder / 'model.mjb'))
    fields = {name: getattr(data, name) for name in FIELDS[1:]}
    fields['efc_active'] = data.efc_active.astype(np.int32)
    np.savez(folder / 'inputs.npz', local_force=local, **fields)
    return folder, postconstraint_contact_wrench(model, data, local), np.stack([state.cfrc_ext for state in states])


@pytest.fixture(scope='module')
def frozen(tmp_path_factory):
    return export(tmp_path_factory.mktemp('contact-wrench') / 'packet')


def run(folder, nenv, backend, destination):
    subprocess.run([sys.executable, '-c', f'from {MODULE} import main; main()', str(folder), str(nenv), backend,
                    str(destination)], check=True)
    return np.load(destination, allow_pickle=False)


def check_c(actual, reference, monkeypatch):
    from tests.support.mujoco_reference.kernel_compare import metrics

    bounds = metrics.Tolerances.load().for_model('*').lookup(SEGMENT, 'cfrc_ext', 'float32')
    result = metrics.check_array('cfrc_ext', actual, reference, *bounds, np.float32)
    assert result.ok and result.n == reference.size, result.line()


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_replay(frozen, nenv, backend, tmp_path, monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    folder, numpy_ref, reference = frozen
    actual = run(folder, nenv, backend, tmp_path / 'actual.npy')
    _testing.assert_kernel_fields(SEGMENT, '*', {'cfrc_ext': actual}, {'cfrc_ext': numpy_ref[:nenv]})
    check_c(actual, reference[:nenv], monkeypatch)
    np.testing.assert_array_equal(actual, reference[:nenv])
    np.testing.assert_array_equal(actual, numpy_ref[:nenv])


def test_isolated_changes(frozen):
    folder, _, reference = frozen
    with np.load(folder / 'inputs.npz', allow_pickle=False) as packet:
        for lane, changed in enumerate(('local_force', 'contact_pos', 'contact_geom'), start=1):
            for name in FIELDS:
                field = packet[name]
                if name == changed:
                    assert np.count_nonzero(np.any(field[lane] != field[0], axis=-1)) == 1
                else:
                    np.testing.assert_array_equal(field[lane], field[0])
    baseline, turned, shifted, swapped, empty = reference[:5]
    np.testing.assert_array_equal(reference[:, :2], 0)
    np.testing.assert_array_equal(empty, 0)
    np.testing.assert_array_equal(turned[2:, 3:] - baseline[2:, 3:], [[0, 128, -128], [0, -128, 128]])
    np.testing.assert_array_equal(shifted[:, 3:], baseline[:, 3:])
    np.testing.assert_array_equal(shifted[2:, :3] - baseline[2:, :3], [[128, 0, -128], [-128, 0, 128]])
    np.testing.assert_array_equal(swapped[3], -baseline[3])


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['swap_moving_bodies', 'ignore_contact_point'])
def test_reject_fault(frozen, fault, tmp_path, monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    folder, numpy_ref, reference = frozen
    (tmp_path / 'model.mjb').write_bytes((folder / 'model.mjb').read_bytes())
    with np.load(folder / 'inputs.npz', allow_pickle=False) as packet:
        fields = {name: packet[name][:1] for name in FIELDS}
    if fault == 'swap_moving_bodies':
        geoms = fields['contact_geom']
        moving = (geoms != 0).all(axis=-1)
        geoms[moving] = geoms[moving][:, ::-1]
    else:
        fields['contact_pos'].fill(0)
    np.savez(tmp_path / 'inputs.npz', **fields)
    actual = run(tmp_path, 1, 'nki', tmp_path / 'fault.npy')
    with pytest.raises(AssertionError, match='cfrc_ext'):
        check_c(actual, reference[:1], monkeypatch)
    with pytest.raises(AssertionError, match=r'^cfrc_ext: .+ > .+'):
        _testing.assert_kernel_fields(SEGMENT, '*', {'cfrc_ext': actual}, {'cfrc_ext': numpy_ref[:1]})


def main():
    if sys.argv[1] == 'export':
        export(Path(sys.argv[2]))
    else:
        replay(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))


@pytest.fixture
def scene():
    return mujoco.MjModel.from_xml_string('''
      <mujoco><option cone="elliptic"/><default><geom contype="0" conaffinity="0"/></default>
        <worldbody><geom name="floor" type="plane" size="2 2 .1"/>
          <body pos="-1 0 .125"><freejoint/><geom size=".125" mass="1"/>
            <body pos="1 0 0"><joint/><geom name="tip" size=".25" mass="1"/></body>
          </body>
          <body pos=".375 0 .125"><freejoint name="ball_joint"/><geom name="ball" size=".25" mass="1"/></body>
        </worldbody><contact><pair geom1="tip" geom2="ball" condim="6"/>
          <pair geom1="floor" geom2="tip" condim="6"/></contact></mujoco>''')


def _snapshot(scene, env=0, lift=0, separate=False, tip_force=(2, -3, 5, 7, 11, -13), floor_force=(0,) * 6):
    source = mujoco.MjData(scene)
    ball = source.joint('ball_joint').qpos
    ball[0] += 4 * separate
    source.qpos[2] += lift
    ball[2] += lift
    source.qpos[1] += env / 8
    ball[1] += env / 8
    mujoco.mj_forward(scene, source)
    for contact in source.contact:
        contact.frame[:] = [0, 1, 0, 0, 0, 1, 1, 0, 0]
        ground = scene.geom('floor').id in contact.geom
        contact.pos[:] = [-.25 if ground else .25, (env + 1) / 8, -.5]
        address = contact.efc_address
        assert address >= 0 and contact.dim == 6
        values = floor_force if ground else tip_force
        source.efc_force[address:address + 6] = np.asarray(values) * (env + 1)
    return source


def _compare(scene, sources, model, data, force, dtype):
    expected = np.stack([ref.cfrc_ext for ref in staged(scene, sources, 'mj_rnePostConstraint')])
    actual = postconstraint_contact_wrench(model, data, force)
    assert_fields({'cfrc_ext': actual}, {'cfrc_ext': expected}, 'rne_postconstraint', dtype=dtype)
    np.testing.assert_array_equal(actual, expected)
    return expected


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case', ['off_center', 'two_sides', 'two_contacts', 'mixed_envs'])
def test_contact_wrench(scene, dtype, case):
    if case == 'off_center':
        sources = [_snapshot(scene, tip_force=(2, 0, 0, 0, 0, 0))]
    elif case == 'two_sides':
        sources = [_snapshot(scene)]
    elif case == 'two_contacts':
        sources = [_snapshot(scene, floor_force=(1, 2, 1, 5, 0, -2))]
    else:
        lifts = [0, 1, 0, 1, 0, 1, 1]
        sources = [_snapshot(scene, env, lift=lift, separate=env == 6) for env, lift in enumerate(lifts)]
        assert [source.ncon for source in sources] == [2, 1, 2, 1, 2, 1, 0]
    model = put_model(scene)
    data = put_data(scene, sources, model, dtype)
    expected = _compare(scene, sources, model, data, contact_force(model, data), dtype)
    tip = scene.geom('tip').bodyid.item()
    assert np.any(expected[0, tip, :3]) and np.any(expected[0, tip, 3:])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('invalid', ['inactive_row', 'empty_slot', 'negative_geom'])
def test_invalid_slot(scene, dtype, invalid):
    source = _snapshot(scene, floor_force=(1,) * 6)
    model = put_model(scene)
    data = put_data(scene, [source], model, dtype)
    force = contact_force(model, data)
    slot = slot_of_contact(scene, source, model)[0]
    assert slot >= 0
    force[0, slot] = np.nan
    if invalid == 'inactive_row':
        data.efc_active[0, make_constraint_layout(model).contact_efc_address[slot]] = False
    elif invalid == 'empty_slot':
        data.contact_cand[0, slot] = -1
    else:
        data.contact_geom[0, slot, 1] = -1
    if invalid == 'negative_geom':
        source.contact[0].geom[1] = -1
    else:
        source.contact[0].efc_address = -1
    _compare(scene, [source], model, data, force, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('flag', ['mjDSBL_CONTACT', 'mjDSBL_CONSTRAINT'])
def test_no_rows(scene, dtype, flag):
    scene.opt.disableflags |= getattr(mujoco.mjtDisableBit, flag)
    source = mujoco.MjData(scene)
    mujoco.mj_forward(scene, source)
    model = put_model(scene)
    data = put_data(scene, [source], model, dtype)
    force = contact_force(model, data)
    assert data.efc_active.shape == (1, 0)
    force.fill(np.nan)
    _compare(scene, [source], model, data, force, dtype)
