"""Sphere–ellipsoid candidate writes against MuJoCo C contacts: the reference, the simulator and the compiled program.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from tests.support.fixtures import assert_fields
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_sphere_ellipsoid.static import BINDING
from tests.constraint.core.test_efc_jac import compile_program
from tests.contact.core.test_narrowphase_sphere_ellipsoid_dispatch import _scene


def _batch(dtype, legacy, count, margin=0., symmetric=False):
    radius, axes = (.087, (.4, .23, .15)) if symmetric else (.1, (.5, .3, .2))
    mjm = _scene(dtype, legacy, radius, axes, margin, 35)
    model = loader.put_model(mjm)
    layout = make_contact_layout(model)
    np.testing.assert_array_equal(layout.pair_geom, [[0, 2], [3, 1], [4, 1]])
    assert layout.ncand == 4
    data = loader.make_data(model, count, dtype)
    rows = np.arange(count)
    data.geom_xmat[:] = np.eye(3)
    data.geom_xpos[:, 2, 2] = 4
    data.geom_xpos[:, 1] = (.125, -.25, .5)
    offsets = [(.43, .18, .05), (.11, -.08, .06), (1., 0., 0.), (0., -.34, 0.), (.55, 0., 0.)]
    if symmetric:
        data.geom_xpos[:, 1] = (.035, -.06, .025)
        offsets = [(.04, .01, 0.)]
    else:
        data.geom_xmat[:, 1] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        data.geom_xmat[3::5, 1] = np.eye(3)
        if margin:
            offsets[1] = (.61, 0., 0.)
    local = np.asarray(offsets, dtype)[rows % len(offsets)]
    data.geom_xpos[:, 3] = data.geom_xpos[:, 1] + np.matvec(data.geom_xmat[:, 1], local)
    data.geom_xpos[:, 4] = data.geom_xpos[:, 1]
    data.geom_xpos[:, 4, 2] += np.where(rows % 2, axes[2] + .05, 2.).astype(dtype)
    data.pair_hit[:, :2] = (rows % 2)[:, None]
    data.pair_hit[:, 2] = 1 - rows % 2
    for index, name in enumerate(BINDING.writes[1:]):
        field = getattr(data, name)
        field.fill(17 + index)
        field[:, 1] = -11 - index
    return mjm, model, data


def _check(batch, result, level):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import segments

    mjm, model, data = batch
    layout = make_contact_layout(model)
    for name in BINDING.writes:
        stop = 1 if name == 'pair_hit' else 2
        np.testing.assert_array_equal(getattr(result, name)[:, :stop], getattr(data, name)[:, :stop])
    state = mujoco.MjData(mjm)
    mujoco.mj_kinematics(mjm, state)
    expected, replay = [], []
    for row in range(data.nenv):
        state.geom_xpos[:] = data.geom_xpos[row]
        state.geom_xmat[:] = data.geom_xmat[row].reshape(-1, 9)
        mujoco.mj_collision(mjm, state)
        contact = mjref.contacts(mjm, state)
        expected.append(contact)
        replay.append(metrics.replay32_source(mjm, state.geom_xpos.copy(), state.geom_xmat.copy(), contact))
        pairs = layout.pair_geom[1:][result.pair_hit[row, 1:].astype(bool)]
        np.testing.assert_array_equal(pairs, contact['geom'])
    native = not mjm.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_NATIVECCD
    if data.nenv >= 3 and native and not mjm.pair_margin.any():
        assert expected[1]['dist'][0] < -mjm.geom_size[3, 0] < expected[0]['dist'][0] < 0
        assert not len(expected[2]['geom'])
    active = result.pair_hit[:, 1:]
    margin = make_contact_params(model.cast(data.dtype)).includemargin[2:]
    np.testing.assert_array_equal(active, result.cand_dist[:, 2:] < margin)
    inactive = ~active.astype(bool)
    cleared = {name: getattr(result, name)[:, 2:][inactive] for name in BINDING.writes[1:]}
    if inactive.any():
        want = {name: np.zeros_like(value) for name, value in cleared.items()}
        want['cand_dist'].fill(CONTACT_INACTIVE_DIST)
        if level == 'kernel':
            from tests.support import kernel_contract_checks as _testing

            _testing.assert_kernel_fields(BINDING.segment, '*', cleared, want)
        else:
            assert_fields(cleared, want, BINDING.segment, dtype=data.dtype)
    got = dict(contact_dist=result.cand_dist[:, 2:], contact_pos=result.cand_pos[:, 2:],
               contact_frame=result.cand_frame[:, 2:], contact_includemargin=np.broadcast_to(margin, active.shape),
               contact_geom=np.broadcast_to(layout.pair_geom[1:], (data.nenv, 2, 2)))
    key = segments.tolerance_key(segments.get(BINDING.segment), mjm=mjm)
    match = metrics.match_contacts(mjm, expected, got, key, metrics.Tolerances.load(), level, data.dtype,
                                   replay=replay if level != 'float64' else None)
    failures = [item.line() for item in match.results if not item.ok]
    assert not failures, '\n'.join(failures)


@pytest.mark.parametrize('legacy', [False, True])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('count', [1, 7])
def test_reference(legacy, dtype, count):
    batch = _batch(dtype, legacy, count, symmetric=count == 1 and not legacy)
    _, model, data = batch
    _check(batch, run_segment(model, data, BINDING.segment, device='reference'), np.dtype(dtype).name)


@pytest.mark.simulator
@pytest.mark.parametrize('legacy,count,margin', [(False, 1, 0.), (False, 7, .02), (True, 7, .02)])
def test_single_group(legacy, count, margin):
    from neuron_sim.contact.narrowphase import sphere_ellipsoid_candidates as candidates
    from tests.support import kernel_contract_checks as _testing

    batch = _batch(np.float32, legacy, count, margin, symmetric=count == 1)
    _, model, data = batch
    kernel = candidates.build(model)
    with _testing.simulator_only():
        result = kernel.simulate(data)
    _check(batch, result, 'float32')


@pytest.mark.parametrize('legacy', [False, True])
@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)])
def test_candidates(legacy, level, tmp_path):
    from neuron_sim.contact.narrowphase import sphere_ellipsoid_candidates as candidates
    from tests.support.mujoco_reference import kernel_compare

    batch = _batch(np.float32, legacy, 129)
    _, model, data = batch
    kernel = candidates.build(model, 2)
    other = candidates.build(_batch(np.float32, not legacy, 1)[1], 2)
    assert candidates.build(model, 2) is kernel and other is not kernel
    assert kernel.reads == ('geom_xpos', 'geom_xmat', *BINDING.writes)
    assert kernel.writes == ('pair_hit', 'cand_dist', 'cand_pos', 'cand_frame')
    _check(batch, run_segment(model, data, BINDING.segment, device='reference'), 'float32')
    args, = kernel.batches(data)
    originals = [field.copy() for field in args]
    if level == 1:
        with kernel_compare.SimWatch(str(Path(candidates.__file__).resolve().parents[3])) as watch:
            outputs = kernel.simulate_batch(*args)
        assert all(item.ok for item in watch.verdict())
    else:
        outputs, seconds, counts = compile_program(kernel, args, tmp_path)
    for before, after in zip(originals, args, strict=True):
        np.testing.assert_array_equal(before, after)
    fields = {}
    for name, output, source in zip(kernel.writes, outputs, args[2:], strict=True):
        assert output.dtype == source.dtype and output.shape == source.shape
        fields[name] = output.reshape(-1, *getattr(data, name).shape[1:])[:data.nenv]
    _check(batch, data.replace(**fields), 'float32' if level == 1 else 'kernel')
