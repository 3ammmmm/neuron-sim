"""Explicit overrides, masked neighbours and ordinary pairs through resident assembly."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.core.contact_assemble import reference as numpy_ref
from tests.support.cases.contact_assembly_chip_reference import build_reference, metrics
from tests.constraint.core.test_efc_jac import compile_program

STAGES = ('approach', 'touch', 'separate', 'handover', 'full', 'ordinary')
STAGE_IDS = range(len(STAGES))
CENTERS = np.array([
    [[0, 0, .151], [.7, 0, .151], [.27, 0, .151]],
    [[0, 0, .136], [.7, 0, .42], [.21, 0, .11]],
    [[0, 0, .46], [.7, 0, .53], [.45, 0, .08]],
    [[0, 0, .42], [.7, 0, .09], [.49, 0, .08]],
    [[0, 0, .09375], [.21875, 0, .09375], [.10, .15, .09375]],
    [[0, 0, .53], [.19, .04, .53], [.8, 0, .08]],
])
TABLE = metrics.Tolerances.load().for_model('*')


def _scene(owner):
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <default><geom size=".125" friction=".36 .003 .001"/></default>
      <worldbody>
        <geom name="floor" type="plane" size="2 2 .1" contype="0" conaffinity="1"/>
        <body><freejoint/><geom name="a"/></body>
        <body><freejoint/><geom name="b" friction=".54 .007 .002"/></body>
        <body><freejoint/><geom name="c" contype="4" conaffinity="0"/></body>
      </worldbody>
      <contact>
        <pair geom1="{owner}" geom2="floor" condim="6" margin=".02" gap=".012"
              friction=".91 .67 .04 .02 .01" solref=".031 .7" solreffriction=".042 .8"
              solimp=".72 .9 .003 .4 3"/>
        <pair geom1="{owner}" geom2="c" condim="4" margin=".008" gap=".018"
              friction=".75 .45 .02 .01 .005" solref=".018 .9" solreffriction=".024 .6"
              solimp=".81 .93 .002 .6 2"/>
      </contact></mujoco>''')


def _reference(scene, stage, count, dtype):
    states = []
    for lane in range(count):
        state = mujoco.MjData(scene)
        positions = state.qpos.reshape(3, 7)[:, :3]
        positions[:] = CENTERS[(stage + lane) % len(STAGES)]
        positions[:, 1] += lane * .00123456789
        states.append(state)
    return build_reference(scene, states, dtype)


def _launch(model, data, backend, folder):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    plan = contact_assemble.build(model)
    assert isinstance(plan, contact_assemble.Assembly)
    assert plan.info == (('broadphase', 'narrowphase_plane_sphere', 'narrowphase_sphere_sphere', 'contact_compact'),)
    batches = (data.nenv + 127) // 128
    if backend == 'nki':
        with _testing.simulator_only():
            output, info = _conv.run_segment(model, data, 'contact_assemble')
        assert info['executed'] == 'simulator' and len(info['steps']) == batches
        return output

    launches = []

    def compiled(leaf, *args):
        path = folder / str(len(launches))
        path.mkdir(parents=True)
        values, _, counts = compile_program(leaf, args, path)
        assert counts
        launches.append(leaf.function)
        return values

    output = plan.run(data, compiled)
    assert launches == [plan.steps[0].function] * batches
    return output


def _aligned(data):
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    first, second = np.moveaxis(data.contact_geom, -1, 0)
    order = np.lexsort((second, first))
    rows = np.arange(data.nenv)[:, None]
    fields = {}
    for name in contact_assemble.BINDING.writes:
        value = getattr(data, name)
        fields[name] = value[rows, order] if name.startswith('contact_') else value
    return fields


def _trace(scene, count, dtype, backend, folder, model=None, stages=STAGE_IDS):
    from tests.support import kernel_contract_checks as _testing

    frames = []
    previous = None
    for stage in stages:
        ref = _reference(scene, stage, count, dtype)
        if model is None:
            model = ref.model
        entry = ref.entry if previous is None else previous.replace(geom_xpos=ref.entry.geom_xpos,
                                                                   geom_xmat=ref.entry.geom_xmat)
        ref = replace(ref, model=model, entry=entry)
        expected = numpy_ref.run(model, entry)
        if dtype == np.float32:
            previous = _launch(model, entry, backend, folder / STAGES[stage])
            _testing.assert_kernel_fields('contact_assemble', '*', _aligned(previous), _aligned(expected))
        else:
            previous = expected
        frames.append((ref, previous))
    return frames


@pytest.fixture(scope='module', params=['nki', 'trn2'])
def traces(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp('explicit')
    result = {}
    for dtype in (np.float64, np.float32):
        first = _scene('a')
        result[dtype, 'a'] = _trace(first, 129, dtype, request.param, folder / 'a')
        result[dtype, 'b'] = _trace(_scene('b'), 7, dtype, request.param, folder / 'b')
        model = result[dtype, 'a'][0][0].model
        result[dtype, 'again'] = _trace(first, 1, dtype, request.param, folder / 'again', model, stages=(4,))
    return result


def _check_candidates(ref, output):
    mjm = ref.mjm
    explicit = list(zip(mjm.pair_geom1, mjm.pair_geom2, strict=True))
    other = mjm.geom('b' if explicit[0][1] == mjm.geom('a').id else 'a').id
    pairs = np.array([explicit[0], (0, other), explicit[1], (1, 2)])
    centers = ref.entry.geom_xpos.astype(np.float64)
    for slot, (first, second) in enumerate(pairs):
        delta = centers[:, second] - centers[:, first]
        if first == 0:
            normal = np.broadcast_to([0., 0., 1.], delta.shape)
            dist = delta[:, 2] - mjm.geom_size[second, 0]
            family = 'plane_sphere'
        else:
            length = np.linalg.norm(delta, axis=1)
            normal = delta / length[:, None]
            dist = length - mjm.geom_size[first, 0] - mjm.geom_size[second, 0]
            family = 'sphere_sphere'
        pos = centers[:, second] - normal * (mjm.geom_size[second, 0] + dist[:, None] / 2)
        limit = mjm.pair_margin[slot // 2] + mjm.pair_gap[slot // 2] if slot % 2 == 0 else 0
        hit = dist <= limit
        np.testing.assert_array_equal(output.pair_hit[:, slot], hit, err_msg='pair filter')
        np.testing.assert_array_equal(output.broadphase_geom[:, slot], np.where(hit[:, None], pairs[slot], -1),
                                      err_msg='broadphase identity')
        for name, actual, want in [('cand_dist', output.cand_dist[:, slot], dist),
                                   ('cand_pos', output.cand_pos[:, slot], pos),
                                   ('cand_frame', output.cand_frame[:, slot, 0], normal)]:
            floor, tol = TABLE.lookup('narrowphase_' + family, name, output.dtype.name)
            report = metrics.check_array(name, actual, want, floor, tol, output.dtype.type)
            assert report.ok, report.line()
    assert output.pair_hit.shape == output.cand_dist.shape == (output.nenv, len(pairs))
    return pairs


def _check(ref, output):
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    pairs = _check_candidates(ref, output)
    active = output.contact_cand >= 0
    np.testing.assert_array_equal(active, output.contact_dist < output.contact_includemargin)
    np.testing.assert_array_equal(output.ncon, active.sum(axis=1))
    np.testing.assert_array_equal(output.ncon, ref.ncon)
    assert not output.flags.any() and not output.overflow_count.any()
    for env, record in enumerate(ref.contacts):
        actual = list(map(tuple, output.contact_geom[env, active[env]]))
        assert len(actual) == len(set(actual)), 'duplicate emission'
        assert set(actual) == set(map(tuple, record['geom'][record['active']])), (env, actual)
    rows = np.nonzero(active)[0]
    sources = output.contact_cand[active]
    np.testing.assert_array_equal(output.contact_geom[active], pairs[sources])
    for field in ('dist', 'pos', 'frame'):
        np.testing.assert_array_equal(getattr(output, 'contact_' + field)[active],
                                      getattr(output, 'cand_' + field)[rows, sources])
    fields = {key: getattr(output, key) for key in contact_assemble.BINDING.writes if key.startswith('contact_')}
    match = metrics.match_contacts(ref.mjm, ref.contacts, fields, 'contact_assemble', TABLE, output.dtype.name,
                                   output.dtype.type, params=True, pointwise=output.dtype == np.float64,
                                   replay=ref.replay)
    errors = [report.line() for report in match.results if not report.ok]
    assert match.results and not errors, '\n'.join(errors)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('owner', ['a', 'b'])
@pytest.mark.parametrize('stage', STAGE_IDS, ids=STAGES)
def test_pair_stages(traces, owner, stage):
    for dtype in (np.float64, np.float32):
        _check(*traces[dtype, owner][stage])


@pytest.mark.simulator
@pytest.mark.compiled
def test_cached_reentry(traces):
    for dtype in (np.float64, np.float32):
        ref, output = traces[dtype, 'again'][0]
        _check(ref, output)
        assert output.ncon[0] == 4
        assert ref.model is traces[dtype, 'a'][0][0].model
        assert ref.model.ngeom == traces[dtype, 'b'][0][0].model.ngeom


@pytest.mark.simulator
@pytest.mark.compiled
def test_equal_depth_permutation(traces):
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    ref, output = traces[np.float32, 'again'][0]
    slots = np.flatnonzero(output.contact_dim[0] == 3)
    assert len(slots) == 2 and np.ptp(output.contact_dist[0, slots]) == 0
    swapped = {}
    for name in contact_assemble.BINDING.writes:
        if name.startswith('contact_'):
            swapped[name] = getattr(output, name).copy()
            swapped[name][0, slots] = swapped[name][0, slots[::-1]]
    _check(ref, output.replace(**swapped))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('fault', ['duplicate emission', 'pair filter', 'broadphase identity', 'friction'])
def test_reject_fault(traces, fault):
    ref, output = traces[np.float32, 'again'][0]
    if fault == 'pair filter':
        hit = output.pair_hit.copy()
        hit[0, 2] = False
        bad = output.replace(pair_hit=hit)
    elif fault == 'broadphase identity':
        geom = output.broadphase_geom.copy()
        geom[0, 2] = (2, 3)
        bad = output.replace(broadphase_geom=geom)
    else:
        explicit = np.flatnonzero(output.contact_cand[0] == 0).item()
        ordinary = np.flatnonzero(output.contact_cand[0] == 1).item()
        field = 'contact_geom' if fault == 'duplicate emission' else 'contact_friction'
        values = getattr(output, field).copy()
        values[0, ordinary] = values[0, explicit]
        bad = output.replace(**{field: values})
    with pytest.raises(AssertionError, match=fault):
        _check(ref, bad)
