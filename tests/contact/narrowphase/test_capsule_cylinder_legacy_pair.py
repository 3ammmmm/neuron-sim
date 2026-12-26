"""Legacy capsule-cylinder pair kernel against MuJoCo C contacts, in the simulator and compiled.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import compiled


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('bir', marks=pytest.mark.compiled)])
def batch(request, tmp_path_factory):
    yield _run(request.param, tmp_path_factory.mktemp(request.param))


def _run(level, directory, count=129):
    from neuron_sim.contact.narrowphase import capsule_cylinder_legacy_pair as pair
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference import mjref

    small = count < 128
    margin = float(np.float32(.016)) if count == 1 else 0.
    capsule = '.1 .2' if small else '.125 .25'
    cylinder = '.3 .4' if small else '.25 .5'
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><option ccd_iterations="{1 if count == 1 else 35}">
      <flag nativeccd="disable" multiccd="{'disable' if count == 1 else 'enable'}"/></option><worldbody>
      <geom name="cyl" type="cylinder" size="{cylinder}"/><body><freejoint/>
      <geom name="cap" type="capsule" size="{capsule}"/></body></worldbody>
      <contact><pair geom1="cap" geom2="cyl" margin="{margin}"/></contact></mujoco>''')
    model.geom_size[:] = model.geom_size.astype(np.float32)
    model.geom_rbound[:] = (np.linalg.norm(model.geom_size[0, :2]), sum(model.geom_size[1, :2]))
    model.opt.ccd_tolerance = np.float32(model.opt.ccd_tolerance)
    centers = [(0, 0, 1), (.35, 0, 0), (0, 0, .75), (0, 0, .76), (.13, .05, .8), (.0625, .0625, .25),
               (.1875, .0625, .5625)]
    pos, mat, references = [], [], []
    if count == 1:
        centers = [(.2, .25, .55)]
    for env in range(count):
        data = mujoco.MjData(model)
        index = env % len(centers)
        quat = (.96, .28, 0, 0) if count == 1 else ((.5, .5, .5, .5) if index == 5 else (1, 0, 0, 0))
        data.qpos[:] = (*centers[index], *quat)
        mujoco.mj_kinematics(model, data)
        if count == 7 and index == 2:
            axis = np.array([.9, .1, .2, .3])
            mujoco.mju_normalize4(axis)
            mujoco.mju_quat2Mat(data.geom_xmat[0], axis)
            data.geom_xmat[1] = data.geom_xmat[0]
            data.geom_xpos[0] = (.1, .2, -.3)
            data.geom_xpos[1] = data.geom_xpos[0] + .55 * data.geom_xmat[0].reshape(3, 3)[:, 2]
        data.geom_xpos[:] = (data.geom_xpos + (env // 7 * .0009765625, 0, 0)).astype(np.float32)
        data.geom_xmat[:] = data.geom_xmat.astype(np.float32)
        mujoco.mj_collision(model, data)
        pos.append(data.geom_xpos.copy())
        mat.append(data.geom_xmat.copy())
        references.append(mjref.contacts(model, data))
    pos, mat = (np.array(values, np.float32) for values in (pos, mat))
    group = (count + 127) // 128
    kernel = pair.build(loader.put_model(model).cast(np.float32), group)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    lanes = np.arange(128 * group) % count
    args = [values[lanes].reshape(shape) for values, shape in zip((pos, mat), kernel.shapes, strict=True)]
    if level == 'nki':
        with _testing.simulator_only():
            actual = kernel.simulate_batch(*args)
    else:
        compile_trn2 = compiled.namespace()['compile_trn2']
        neff, actual = compile_trn2(kernel.function, *args, artifacts_dir=str(directory), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    fields = []
    for value, width, dtype in zip(actual, (1, 1, 3, 9), (np.int32, np.float32, np.float32, np.float32), strict=True):
        assert value.shape == (128, group, 5, width)
        assert value.dtype == dtype
        fields.append(value.reshape(-1, 5, width)[:count])
    return model, pos, mat, references, fields, 'float32' if level == 'nki' else 'kernel'


def _check(batch, environments, *, broadcast=False, remove=False):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import runner
    from tests.support.mujoco_reference import segments

    model, pos, mat, references, fields, level = batch
    key = segments.tolerance_key(segments.get('narrowphase_capsule_cylinder'), mjm=model)
    tols = metrics.Tolerances.load().for_model('*')
    errors = {}
    margin = model.pair_margin[0]
    for env in environments:
        valid, dist, point, frame = (field[[0 if broadcast else env]].copy() for field in fields)
        assert valid.dtype == np.int32 and np.isin(valid, (0, 1)).all()
        valid = valid[..., 0].astype(bool)
        if remove:
            valid[:, 1:] = False
        dist = dist[..., 0]
        if not remove:
            np.testing.assert_array_equal(dist[~valid], 0.)
            assert np.all(dist[valid] < margin)
            assert not point[~valid].any() and not frame[~valid].any()
        decoded = runner.decode_candidates(dict(cand_dist=np.where(valid, dist, np.float32(1)), cand_pos=point,
                                           cand_frame=frame), dict(geom=np.tile((1, 0), (5, 1)), dim=np.full(5, 3),
                                           includemargin=np.full(5, margin)), 1)
        replay = metrics.replay32_source(model, pos[env], mat[env], references[env])
        match = metrics.match_contacts(model, [references[env]], decoded, key, tols, level, np.float32, replay=[replay])
        failed = [item.line() for item in match.results if not item.ok]
        if failed:
            record = dict(mask=valid.tolist(), dist=dist[valid].tolist(), pos=point[valid].tolist(),
                          frame=frame[valid].tolist())
            alternative = replay(1, 0)
            if alternative is not None:
                replay_match = metrics.match_contacts(model, [alternative], decoded, key, tols, level, np.float32)
                failed.extend('replay: ' + item.line() for item in replay_match.results if not item.ok)
            raise AssertionError((env, record, failed))
        for result in match.results:
            errors[result.field] = max(errors.get(result.field, 0.), result.err)


@pytest.mark.parametrize('environments', [range(1), range(1, 3), range(3, 7), range(7, 129)])
def test_real_contacts(batch, environments):
    _check(batch, environments)


def test_reject_broadcast(batch):
    with pytest.raises(AssertionError):
        _check(batch, [2], broadcast=True)


def test_reject_missing_trial(batch):
    with pytest.raises(AssertionError):
        _check(batch, [1, 5], remove=True)


@pytest.mark.parametrize('count', [1, 7])
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('bir', marks=pytest.mark.compiled)])
def test_smaller_batches(count, level, monkeypatch, tmp_path):
    batch = _run(level, tmp_path, count)
    _check(batch, range(count))
    if count == 7:
        model, pos, mat, references, fields, precision = batch
        valid, dist, point, frame = fields
        reflected = frame.copy()
        reflected[2, :, 6:9] *= -1
        with pytest.raises(AssertionError, match='contact_frame'):
            _check((model, pos, mat, references, (valid, dist, point, reflected), precision), [2])
