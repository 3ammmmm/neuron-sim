from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.primitives.support.reference import jac
from tests.support import compiled
from tests.support import fixtures as testing


def inputs(model, group, count, ncand):
    size = 128 * group
    rng = np.random.default_rng(517)
    fields = [rng.normal(size=(128, group, rows, width)).astype('f') for rows, width in
              ((model.nv, 6), (model.nbody, 3), (count, 3))]
    ids = (np.arange(size * count) % (ncand + 1) - 1).astype('i').reshape(128, group, count, 1)
    return *fields, ids


def references(model, args, pairs, dynamic):
    cdof, com, points, cand = (arg.reshape(-1, *arg.shape[2:]) for arg in args)
    state = SimpleNamespace(cdof=cdof, subtree_com=com)
    first, second = np.asarray(pairs).T
    if not dynamic:
        left = jac(model, state, points, first)
        right = jac(model, state, points, second)
        return tuple(high - low for high, low in zip(right, left, strict=True))
    fields = ([], [])
    for slot in range(points.shape[1]):
        ids = cand[:, slot, 0]
        point = np.repeat(points[:, slot:slot+1], len(pairs), axis=1)
        left, right = jac(model, state, point, first), jac(model, state, point, second)
        for dest, high, low in zip(fields, right, left, strict=True):
            value = (high - low)[np.arange(len(ids)), ids.clip(0, len(pairs)-1)]
            dest.append(np.where(((ids >= 0) & (ids < len(pairs)))[:, None, None], value, 0))
    return tuple(np.stack(field, axis=1) for field in fields)


def check(actual, expected, name, limit=None):
    from tests.support import kernel_contract_checks as _testing

    errors = []
    for got, want in zip(actual, expected, strict=True):
        got = got.reshape(want.shape)[:limit]
        want = want[:limit]
        _testing.assert_kernel_fields('constraint_assemble', name, {'efc_J': got}, {'efc_J': want})
        errors.append(np.max(np.abs(got-want), initial=0))
    return max(errors)


def combined(name, group):
    import nki.language as nl

    from neuron_sim.constraint.core import efc_jac as _efc_jac

    model = loader.put_model(testing.model(name))
    pairs = ((1, 0), (2, 1), (1, 1), (0, 3))
    args = inputs(model, group, 4, len(pairs))
    sizes = [(model.nv, 6), (model.nbody, 3), (4, 3), (4, 1, nl.int32)]
    first, second = zip(*pairs, strict=True)

    def emit(cx, cdof, com, points, cand):
        left = _efc_jac.emit_jac(cx, model, cdof, com, points, first)
        right = _efc_jac.emit_jac(cx, model, cdof, com, points, second)
        slow = tuple(cx.binary('sub', high, low) for high, low in zip(right, left, strict=True))
        for tile in (*left, *right):
            cx.release(tile)
        fast = _efc_jac.emit_pair(cx, model, cdof, com, points, pairs)
        selected = _efc_jac.emit_pair(cx, model, cdof, com, points, pairs, contact_cand=cand)
        return *slow, *fast, *selected

    expected = references(model, args, pairs, False)
    return (_efc_jac._wrapper(model, group, sizes, emit), args,
            (*expected, *expected, *references(model, args, pairs, True)))


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 128, 129])
def test_routes_and_padding(nenv):
    import nki

    from tests.support import kernel_contract_checks as _testing

    kernel, args, expected = combined('pendula', (nenv + 127) // 128)
    previous = None
    for pad in (0, -13):
        for arg in args:
            arg.reshape(-1, *arg.shape[2:])[nenv:] = pad
        with _testing.simulator_only():
            actual = nki.simulate(kernel.function)(*args)
        check(actual, expected, 'pendula', nenv)
        if previous is not None:
            for first, second in zip(previous, actual, strict=True):
                np.testing.assert_array_equal(first.reshape(-1, *first.shape[2:])[:nenv],
                                              second.reshape(-1, *second.shape[2:])[:nenv])
        previous = actual


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('name', ['humanoid', 'pendula'])
@pytest.mark.parametrize('group', [1, 4])
def test_compile_simulated(name, group, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    kernel, args, expected = combined(name, group)
    with _testing.simulator_only():
        check(nki.simulate(kernel.function)(*args), expected, name)
    actual, seconds, counts = compile_program(kernel, args, tmp_path)
    check(actual, expected, name)


def compile_program(kernel, args, tmp_path):
    compiler = compiled.fresh()
    start = perf_counter()
    neff, actual = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
    seconds = perf_counter() - start
    assert Path(neff).stat().st_size > 0
    return actual, seconds, compiler.instruction_counts(tmp_path)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('cap', [1, 4])
def test_contact_stream(cap, tmp_path):
    import nki
    import nki.language as nl

    from neuron_sim.constraint.core import efc_jac as _efc_jac
    from tests.support import kernel_contract_checks as _testing

    xml = f'''<mujoco><custom><numeric name="max_contact_points" data="{cap}"/></custom><worldbody>
    <geom type="plane" size="1 1 .1"/><body><joint/><geom size=".1"/></body>
    <body><joint/><geom size=".1"/></body></worldbody></mujoco>'''
    model = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    layout = make_contact_layout(model)
    args = inputs(model, 1, layout.ncon_max, layout.ncand)
    pairs = model.geom_bodyid[layout.pair_geom]
    sizes = [(model.nv, 6), (model.nbody, 3), (layout.ncon_max, 3), (layout.ncon_max, 1, nl.int32)]

    def emit(cx, cdof, com, points, cand):
        dest = cx.temp(layout.ncon_max * model.nv, 3)
        def use(context, slot, pos, rot):
            context.issue('sub', dest.rows(slot*model.nv, model.nv), pos, rot)
        _efc_jac.emit_contact(cx, model, cdof, com, points, cand, consume=use)
        single = _efc_jac.emit_jac(cx, model, cdof, com, points, (1,) * layout.ncon_max)
        return dest, *single

    kernel = _efc_jac._wrapper(model, 1, sizes, emit)
    compacted = layout.ncand > layout.ncon_max
    assert bool(kernel.instructions['Tensor']) == compacted
    pos, rot = references(model, args, pairs, compacted)
    single = references(model, args, [(0, 1)] * layout.ncon_max, False)
    expected = (pos-rot, *single)
    with _testing.simulator_only():
        actual = nki.simulate(kernel.function)(*args)
    check(actual, expected, 'pendula')
    actual, seconds, counts = compile_program(kernel, args, tmp_path)
    check(actual, expected, 'pendula')


@pytest.mark.simulator
@pytest.mark.compiled
def test_candidate_block_boundary(tmp_path):
    import nki
    import nki.language as nl

    from neuron_sim.constraint.core import efc_jac as _efc_jac
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(testing.model('humanoid'))
    pairs = [(index % model.nbody, (index + 7) % model.nbody) for index in range(131)]
    args = inputs(model, 1, 1, len(pairs))
    args[-1].flat[:] = np.resize([-1, 0, 1, 127, 128, 129, 130, 131], 128)
    expected = references(model, args, pairs, True)
    kernel = _efc_jac._wrapper(model, 1, [(model.nv, 6), (model.nbody, 3), (1, 3), (1, 1, nl.int32)],
                               lambda cx, cdof, com, points, cand:
                               _efc_jac.emit_pair(cx, model, cdof, com, points, pairs, contact_cand=cand))
    with _testing.simulator_only():
        actual = nki.simulate(kernel.function)(*args)
    check(actual, expected, 'humanoid')
    actual, _, _ = compile_program(kernel, args, tmp_path)
    check(actual, expected, 'humanoid')


@pytest.mark.simulator
@pytest.mark.parametrize('name', ['pendula', 'humanoid'])
def test_static_single_body(name):
    import nki

    from neuron_sim.constraint.core import efc_jac as _efc_jac
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model(name)
    model = loader.put_model(mjm)
    bodies = (0, model.nbody - 1, model.nbody // 2, 1)
    args = inputs(model, 1, len(bodies), 1)[:3]
    data = loader.put_data(mjm, testing.staged(mjm, testing.states(mjm, 7, 301), 'mj_forward'), model, np.float32)
    args[0][:7, 0], args[1][:7, 0] = data.cdof, data.subtree_com
    expected = jac(model, data, args[2][:7, 0], bodies)
    with _testing.simulator_only():
        actual = nki.simulate(_efc_jac.build(model, bodies=bodies).function)(*args)
    check(tuple(tile[:7] for tile in actual), expected, name)


@pytest.mark.simulator
def test_build_capacity():
    from neuron_sim.constraint.core import efc_jac as _efc_jac
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(testing.model('humanoid'))
    assert _efc_jac.build(model) is _efc_jac.build(model)
    assert _testing.check_capacity('_efc_jac', 'humanoid', 4) < _conv.CAPACITY
    with pytest.raises(_conv.CapacityError, match='nv=27.*212984'):
        _efc_jac.build(model, 1024)
