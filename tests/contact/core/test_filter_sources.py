"""Independent geom masks and body exclusions across resident sphere assemblies."""

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.core.contact_assemble import reference as numpy_ref
from tests.support.cases.contact_assembly_chip_reference import build_reference, metrics
from tests.constraint.core.test_efc_jac import compile_program

TABLE = metrics.Tolerances.load().for_model('*')
FILTERS = ('none', 'mask', 'exclude', 'both')


def _scene(mode, reverse):
    siblings = ['<geom name="a" pos="0 .03125 0" contype="1" conaffinity="4"/>',
                '<geom name="d" pos="0 -.03125 0" contype="2" conaffinity="4"/>']
    if reverse:
        siblings.reverse()
    affinity = 2 if mode in ('mask', 'both') else 3
    excluded = 'C' if mode in ('exclude', 'both') else 'world'
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <default><geom type="sphere" size=".125"/></default>
      <worldbody>
        <body name="A"><freejoint/>{''.join(siblings)}</body>
        <body name="B"><freejoint/><geom name="b" contype="8" conaffinity="{affinity}"/></body>
        <body name="C"><freejoint/><geom name="c" contype="4" conaffinity="8"/></body>
      </worldbody>
      <contact><exclude body1="A" body2="{excluded}"/></contact>
    </mujoco>''')


def _frame(scene, size, phase, dtype):
    states = []
    for env in range(size):
        state = mujoco.MjData(scene)
        centers = state.qpos.reshape(3, 7)[:, :3]
        centers[:, 2] = env * .00123456789
        centers[1, 0] = .109375
        centers[2, 0] = (-.09375, -.1875, -.125)[(env + phase) % 3]
        if env % 5 == 3:
            centers[1:, 0] *= 4
        states.append(state)
    return build_reference(scene, states, dtype)


def _pairs(ref, mode):
    names = {('a', 'b'), ('d', 'b'), ('a', 'c'), ('d', 'c'), ('b', 'c')}
    if mode in ('mask', 'both'):
        names.remove(('a', 'b'))
    if mode in ('exclude', 'both'):
        names -= {('a', 'c'), ('d', 'c')}
    pairs = [tuple(ref.mjm.geom(name).id for name in pair) for pair in names]
    bodies = ref.mjm.geom_bodyid
    return np.array(sorted(pairs, key=lambda pair: (bodies[pair[0]], bodies[pair[1]], *pair)))


def _check(ref, output, pairs):
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    hit = np.zeros((output.nenv, len(pairs)), dtype=bool)
    for env, record in enumerate(ref.contacts):
        retained = set(map(tuple, record['geom'][record['active']]))
        hit[env] = [tuple(pair) in retained for pair in pairs]
        assert hit[env].sum() == len(retained)
    np.testing.assert_array_equal(output.pair_hit, hit, err_msg='filtered candidates')
    np.testing.assert_array_equal(output.broadphase_geom, np.where(hit[..., None], pairs, -1))
    np.testing.assert_array_equal(output.cand_dist < 0, hit)
    active = output.contact_cand >= 0
    np.testing.assert_array_equal(active, output.contact_dist < output.contact_includemargin)
    np.testing.assert_array_equal(output.ncon, active.sum(axis=1))
    np.testing.assert_array_equal(output.ncon, ref.ncon)
    assert not output.flags.any() and not output.overflow_count.any()
    owners = output.contact_cand[active]
    rows = np.nonzero(active)[0]
    np.testing.assert_array_equal(output.contact_cand[~active], -1)
    np.testing.assert_array_equal(output.contact_geom[active], pairs[owners])
    emitted = np.zeros_like(hit, dtype=int)
    np.add.at(emitted, (rows, owners), 1)
    np.testing.assert_array_equal(emitted, hit)
    for field in ('dist', 'pos', 'frame'):
        np.testing.assert_array_equal(getattr(output, 'contact_' + field)[active],
                                      getattr(output, 'cand_' + field)[rows, owners])
    fields = {name: getattr(output, name) for name in contact_assemble.BINDING.writes if name.startswith('contact_')}
    match = metrics.match_contacts(ref.mjm, ref.contacts, fields, 'contact_assemble', TABLE, output.dtype.name,
                                   output.dtype.type, params=True, pointwise=output.dtype == np.float64,
                                   replay=ref.replay)
    assert match.results
    for report in match.results:
        assert report.ok, report.line()


def _launch(plan, entry, backend, folder):
    from tests.support import kernel_contract_checks as _testing

    if backend == 'nki':
        with _testing.simulator_only():
            return plan.simulate(entry)
    batches = []

    def compiled(leaf, *args):
        path = folder / str(len(batches))
        path.mkdir(parents=True)
        values, _, counts = compile_program(leaf, args, path)
        assert counts
        batches.append(leaf.function)
        return values

    result = plan.run(entry, compiled)
    assert batches == [plan.steps[0].function] * ((entry.nenv + 127) // 128)
    return result


def _by_source(data):
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    order = np.argsort(data.contact_cand, axis=1, kind='stable')
    rows = np.arange(data.nenv)[:, None]
    return {name: getattr(data, name)[rows, order] if name.startswith('contact_') else getattr(data, name)
            for name in contact_assemble.BINDING.writes}


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('mode', FILTERS)
@pytest.mark.parametrize(('reverse', 'size'), [(False, 7), (True, 129), (False, 1)])
def test_filter_sources(backend, mode, reverse, size, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    scene = _scene(mode, reverse)
    assert (scene.nbody, scene.ngeom, scene.nexclude) == (4, 4, 1)
    for dtype in (np.float64, np.float32):
        previous = None
        for phase in range(3):
            ref = _frame(scene, size, phase, dtype)
            if previous is None:
                model = ref.model
                pairs = _pairs(ref, mode)
                entry = ref.entry
                if dtype == np.float32:
                    plan = contact_assemble.build(model)
                    assert plan.info == (('broadphase', 'narrowphase_sphere_sphere', 'contact_compact'),)
            else:
                entry = previous.replace(geom_xpos=ref.entry.geom_xpos, geom_xmat=ref.entry.geom_xmat)
            expected = numpy_ref.run(model, entry)
            _check(ref, expected, pairs)
            previous = expected
            if dtype == np.float32:
                previous = _launch(plan, entry, backend, tmp_path / str(phase))
                _check(ref, previous, pairs)
                _testing.assert_kernel_fields('contact_assemble', '*', _by_source(previous), _by_source(expected))
            assert previous.pair_hit[0, -1] == (phase != 1)
            assert previous.ncon[0] == len(pairs) - (phase == 1)
