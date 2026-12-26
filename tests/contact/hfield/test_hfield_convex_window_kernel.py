"""Moving-window height-field/convex kernel on the NKI simulator, against the window reference.

Fields larger than four prisms give each height-field/box and height-field/mesh pair a window of
prisms that follows the solid. These tests check the kernel's written fields against the reference,
the 50-contact pair limit, padding independence, the structure of the emitted operations,
that small fields keep the whole-field path, that a box carrying a cone beside a plain box builds, and that
the window kernel fits SBUF, names the pair when it does not, and compiles.
"""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.hfield.narrowphase_hfield_convex import reference as numpy_ref
from neuron_sim.contact.hfield.narrowphase_hfield_convex import static
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from tests.contact.hfield import test_hfield_convex_window as window
from tests.contact.hfield import test_narrowphase_hfield_convex as whole
from tests.support.contact import hfield_pair_limit
from tests.support.contact.tile_kinds import convex_tile_kinds

SEGMENT = static.BINDING.segment
KINDS = window.KINDS
GROUPS = [(128, 1), (256, 2)]
CAND = ('cand_dist', 'cand_pos', 'cand_frame')
LIMIT_KINDS = {'prism_ids', 'prism_min', 'prism_max', 'prism_sum', 'prism_equal', 'prism_delta', 'prism_nearest'}


def _window_table(model):
    """The static table of a model whose height-field/convex pairs all use a moving window."""
    table = static.tables(model)
    assert table is not None
    _, intervals, rows = table
    assert rows and all(row[4] is not None for row in rows)
    for (_, width), row in zip(intervals, rows, strict=True):
        assert width == 2 * row[4][0] * row[4][1]
    return table


def _simulate(model, data, group):
    """Kernel outputs from the NKI simulator, keyed by written field."""
    from neuron_sim.contact.hfield.narrowphase_hfield_convex import kernel
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        program = kernel.build(model, group)
        return _testing._outputs(model, data, program, 'sim')


def _context(model):
    """An emission context holding only the fields the narrowphase stage reads and writes."""
    from neuron_sim.runtime import conv as _conv

    context = _conv.Context(1)
    count = make_contact_layout(model).ncand
    for name, rows, width in [('geom_xpos', model.ngeom, 3), ('geom_xmat', model.ngeom, 9),
                              ('cand_dist', count, 1), ('cand_pos', count, 3), ('cand_frame', count, 9)]:
        context.fields[name] = context.temp(rows, width)
    return context


def _body_kinds(body):
    """Operation kinds inside a prism loop body, with the clip_edges loops opened."""
    for kind, _, _, inner in body:
        if kind == 'clip_edges':
            yield from _body_kinds(inner)
        else:
            yield kind


def _kinds(ops):
    """Kinds of every operation in an emitted stream, with the prisms and clip_edges loops opened."""
    for op in ops:
        assert isinstance(op, tuple) and len(op) == 4 and isinstance(op[0], str), f'malformed operation {op!r}'
        yield op[0]
        if op[0] in ('prisms', 'clip_edges'):
            yield from _kinds(op[3])


def _emitted(model):
    """Emit the narrowphase stage once and return the kinds of all its operations and its prism loops.

    Every prism loop body may issue only the plain tile operations of the convex lowering.
    """
    from neuron_sim.contact.hfield.narrowphase_hfield_convex import kernel

    context = _context(model)
    kernel.emit(context, model)
    ops = tuple(context.ops)
    loops = [op for op in ops if op[0] == 'prisms']
    for _, _, _, body in loops:
        outside = sorted(set(_body_kinds(body)) - convex_tile_kinds())
        assert not outside, f'operations a prism loop may not issue: {outside}'
    return set(_kinds(ops)), loops


def _check_limited(model, data, got):
    """Compare a scene above the pair limit with the window reference (hfield_pair_limit.check_limited)."""
    (interval,) = _window_table(model)[1]
    return hfield_pair_limit.check_limited(numpy_ref, SEGMENT, interval, model, data, got)


@pytest.mark.simulator
@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize(('nenv', 'group'), GROUPS)
def test_fields(kind, nenv, group):
    _, model, data, _ = window.window_inputs(kind, nenv)
    _window_table(model)
    expected = numpy_ref.run(model, data)
    counts = np.asarray(expected.ncon).ravel()
    assert (counts > 0).any() and (counts == 0).any()
    whole._compare(SimpleNamespace(**_simulate(model, data, group)), expected)


@pytest.mark.simulator
@pytest.mark.parametrize(('nenv', 'group'), GROUPS)
def test_limit(nenv, group):
    _, model, data, _ = window.limit_inputs(nenv)
    (_, width), = _window_table(model)[1]
    assert width > mujoco.mjMAXCONPAIR
    got = _simulate(model, data, group)
    counts = np.asarray(got['ncon']).ravel()
    assert (counts <= mujoco.mjMAXCONPAIR).all()
    assert counts.max() == mujoco.mjMAXCONPAIR
    assert _check_limited(model, data, got) > 0


@pytest.mark.simulator
@pytest.mark.parametrize('kind', KINDS)
def test_padding(kind, monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    def inputs(_segment, _model, nenv, _seed):
        _, model, data, _ = window.window_inputs(kind, nenv)
        return model, data

    monkeypatch.setattr(_testing, 'fixture', inputs)
    _testing.check_padding(SEGMENT, '*')


@pytest.mark.simulator
@pytest.mark.parametrize('kind', KINDS)
def test_window_loop(kind):
    _, model, _, _ = window.window_inputs(kind, 1)
    model = model.cast(np.float32)
    (start, width), = _window_table(model)[1]
    kinds, loops = _emitted(model)
    assert {'height_row', 'prisms', 'clip_edges'} <= kinds
    assert not kinds & LIMIT_KINDS
    (_, bounds, (loads, stores), _), = loops
    assert bounds == (0, width) and len(loads) == 1 and len(stores) == len(CAND)


@pytest.mark.simulator
def test_window_loop_limit():
    _, model, _, _ = window.limit_inputs(1)
    model = model.cast(np.float32)
    _window_table(model)
    kinds, loops = _emitted(model)
    assert {'height_row', 'prisms', 'prism_ids', 'prism_min', 'prism_nearest'} <= kinds
    assert len(loops) == 1


@pytest.mark.simulator
@pytest.mark.parametrize('declared', [False, True])
def test_cone_carrier_beside_plain_box(declared):
    """A box carrying a cone and a plain box on one large field: the kernel builds and emits, leaves the cone
    slots inactive and matches the reference in every written field."""
    _, model, data = window.cone_carrier_inputs(128, declared, np.float32)
    _, intervals, rows = static.tables(model.cast(np.float32))
    windows = [row[4] for row in rows]
    assert static.CONE in windows and any(window not in (None, static.CONE) for window in windows)
    (cone_start, _), = [interval for interval, row in zip(intervals, rows, strict=True) if row[4] == static.CONE]
    kinds, loops = _emitted(model.cast(np.float32))
    assert 'height_row' in kinds and len(loops) == 1
    expected = numpy_ref.run(model, data)
    assert np.asarray(expected.ncon).any()
    got = _simulate(model, data, 1)
    whole._compare(SimpleNamespace(**got), expected)
    np.testing.assert_array_equal(np.asarray(got['cand_dist'])[:, cone_start:cone_start + 4], CONTACT_INACTIVE_DIST)


@pytest.mark.simulator
def test_whole_field_unchanged():
    _, model = whole.scene(np.float32)
    model = model.cast(np.float32)
    _, intervals, rows = static.tables(model)
    assert len(rows) == 2 and all(row[4] is None for row in rows)
    kinds, loops = _emitted(model)
    assert 'height_row' not in kinds and not kinds & LIMIT_KINDS
    assert len(loops) == len(rows)
    for (_, bounds, (loads, stores), _), (start, _) in zip(loops, intervals, strict=True):
        assert bounds == (start, 4) and len(loads) == 5 and len(stores) == len(CAND)


@pytest.mark.simulator
@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('group', [1, 2])
def test_capacity(kind, group):
    from neuron_sim.contact.hfield.narrowphase_hfield_convex import kernel
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    _, model, _, _ = window.window_inputs(kind, 1)
    _window_table(model)
    program = kernel.build(model, group)
    assert program.sbuf_peak <= _conv.CAPACITY, _testing.instruction_report(program)
    assert kernel.sbuf_bytes(model, group) == program.sbuf_peak


@pytest.mark.simulator
@pytest.mark.parametrize('samples', [37, 65])
def test_capacity_error_names_window(samples):
    """A window too large for SBUF raises CapacityError naming the pair, its geoms and its window.

    The LIMIT_XML box on a 37x37 field (cells of 1/36) has a 22x22 window: the candidate and contact tables
    fit and the window scratch does not. On a 65x65 field (cells of 1/64) the 38x38 window makes the tables
    themselves overflow before any window scratch is taken. Both errors name the window.
    """
    from neuron_sim.contact.hfield.narrowphase_hfield_convex import kernel
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime import loader

    xml = window.LIMIT_XML.replace('nrow="17" ncol="17"', f'nrow="{samples}" ncol="{samples}"')
    model = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    (rows, cols), = (row[4] for row in _window_table(model.cast(np.float32))[2])
    assert 2 * rows * cols > 800
    message = rf'hfield_convex pair 0 \(geoms 0, 1\): window {rows}x{cols} = {2 * rows * cols} prism slots'
    with pytest.raises(_conv.CapacityError, match=message):
        kernel.build(model)


@pytest.mark.compiled
@pytest.mark.parametrize('kind', KINDS)
def test_compile(kind):
    from neuron_sim.contact.hfield.narrowphase_hfield_convex import kernel

    _, model, _, _ = window.window_inputs(kind, 1)
    _window_table(model)
    assert kernel.build(model).compile()['seconds'] > 0
