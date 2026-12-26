"""Slot provenance, independently enumerated in integer units of 1/128."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from tests.support import compiled

ENVIRONMENTS = (1, 7, 128, 129)
SOURCES = ((0, 1, 0, 0), (0, 2, 1, 0), (0, 2, 1, 1), (3, 4, 2, 0))
POSES = ((11, 12, 28), (24, 16, 40), (24, 24, 40), (8, 14, 39), (19, 10, 25))


def scene(capped):
    limit = '<custom><numeric name="max_contact_points" data="2"/></custom>' if capped else ''
    return loader.put_model(loader.compile_source(f'''<mujoco>{limit}<worldbody>
      <geom type="plane" size="2 2 .1" condim="1" contype="1" conaffinity="2"/>
      <body><freejoint/><geom size=".125" contype="2" conaffinity="1"/></body>
      <body><freejoint/><geom type="capsule" size=".125 .0390625" contype="2" conaffinity="1"/></body>
      <body><freejoint/><geom size=".125" condim="1" contype="4" conaffinity="4"/></body>
      <body><freejoint/><geom size=".125" condim="1" contype="4" conaffinity="4"/></body>
    </worldbody></mujoco>''')).cast(np.float32)


def expected(codes, sources=SOURCES):
    valid = codes >= 0
    records = np.full((*codes.shape, 4), -1, np.int32)
    for env, row in enumerate(codes):
        for slot, code in enumerate(row):
            if code >= 0:
                records[env, slot] = sources[code]
    return dict(origin_geom=records[:, :, :2], origin_pair=records[:, :, 2], origin_local=records[:, :, 3],
                origin_cand=codes, origin_valid=valid.astype(np.int32), origin_count=valid.sum(1, dtype=np.int32))


def case(nenv, capped, *, device=False):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.core.contact_assemble import kernel as device_assembly

    model = scene(capped)
    data = loader.make_data(model, nenv, np.float32)
    positions = np.zeros_like(data.geom_xpos)
    rotations = np.broadcast_to(np.eye(3, dtype=np.float32), data.geom_xmat.shape).copy()
    rotations[:, 2] = [[.6, 0, .8], [0, 1, 0], [-.8, 0, .6]]
    codes = np.full((nenv, 3 if capped else 4), -1, np.int32)
    targets = np.full((nenv, 4), -1, np.int32)
    active = np.zeros_like(targets)
    for env in range(nenv):
        sphere, capsule, gap = POSES[env % len(POSES)]
        positions[env, 1:, 2] = np.array([sphere, capsule, 128, 128]) / 128
        positions[env, 1:, 0] = [-1, 1, 0, gap / 128]
        depth = (sphere - 16, capsule + 3 - 16, capsule - 3 - 16, gap - 32)
        order = sorted(range(3), key=depth.__getitem__)[:2] if capped else range(3)
        active[env] = [value < 0 for value in depth]
        for slot, code in enumerate((3, *order)):
            if active[env, code]:
                codes[env, slot] = code
                targets[env, code] = slot
    data = data.replace(geom_xpos=positions, geom_xmat=rotations)
    assembled = contact_assemble.run(model, data)
    reference = expected(codes)
    np.testing.assert_array_equal(assembled.contact_cand, codes)
    np.testing.assert_array_equal(assembled.ncon, reference['origin_count'])
    np.testing.assert_array_equal(assembled.contact_geom[codes >= 0], reference['origin_geom'][codes >= 0])
    if device:
        with _testing.simulator_only():
            assembled = device_assembly.build(model).simulate(data)
        return model, assembled, reference
    inputs = SimpleNamespace(nenv=nenv, ncon=assembled.ncon, contact_cand=assembled.contact_cand.copy(),
                             cand_count=active, cand_target=targets)
    return model, inputs, reference


def check(actual, reference):
    assert actual.keys() == reference.keys()
    for name, values in reference.items():
        np.testing.assert_array_equal(actual[name], values, strict=True, err_msg=name)


def execute(leaf, inputs, launch=None):
    from tests.support import kernel_contract_checks as _testing

    chunks = []
    for args in leaf.batches(inputs):
        if launch is None:
            with _testing.simulator_only():
                outputs = leaf.simulate_batch(*args)
        else:
            outputs = launch(leaf.function, args)
        chunks.append(outputs if isinstance(outputs, tuple) else (outputs,))
    assert len(chunks) == (inputs.nenv + 128 * leaf.G - 1) // (128 * leaf.G)
    result = {}
    for name, parts in zip(leaf.writes, zip(*chunks, strict=True), strict=True):
        values = np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:inputs.nenv]
        if name != 'origin_geom':
            values = values.squeeze(-1)
        result[name] = values[:, 0] if name == 'origin_count' else values
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', ENVIRONMENTS)
@pytest.mark.parametrize('capped', [False, True])
@pytest.mark.parametrize('forward', [False, True])
def test_assembly(nenv, capped, forward):
    from neuron_sim.contact.core import resident_contact_origin as origin

    model, inputs, reference = case(nenv, capped)
    check(execute(origin.build(model, forward=forward), inputs), reference)


@pytest.mark.simulator
@pytest.mark.parametrize('capped', [False, True])
def test_resident_ports(capped):
    from neuron_sim.runtime import resident_plan as _resident_plan
    from neuron_sim.contact.core import resident_contact_origin as origin

    model, data, reference = case(129, capped, device=True)
    leaf = origin.build(model)
    inputs = {name: name for name in leaf.reads}
    outputs = {name: name for name in leaf.writes}
    types = {name: _resident_plan.Tensor(array.shape[1:], np.int32) for name, array in reference.items()}
    stage = _resident_plan.Stage('decode', leaf, inputs, outputs, auxiliary=types)
    plan = _resident_plan.Plan(inputs, types, (stage,), {})
    step, = _resident_plan.build(model, plan).steps
    check(execute(step.kernel, data), reference)


@pytest.mark.simulator
def test_geometry_order_is_not_numeric():
    from neuron_sim.contact.core import resident_contact_origin as origin

    model = loader.put_model(loader.compile_source('''<mujoco><worldbody>
      <body><freejoint/><geom type="capsule" size=".1 .2"/></body>
      <body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'''))
    codes = np.array([[0]], np.int32)
    inputs = SimpleNamespace(nenv=1, ncon=np.array([1], np.int32), contact_cand=codes)
    check(execute(origin.build(model), inputs), expected(codes, [(1, 0, 0, 0)]))


def malformed():
    model, inputs, _ = case(7, True)
    inputs.contact_cand[:] = [3, 2, 0]
    inputs.ncon[:] = 3
    inputs.cand_count[:] = 1
    inputs.cand_target[:] = [2, -1, 1, 0]
    inputs.contact_cand[:4, 1] = [-2, 4, np.iinfo(np.int32).max, 3]
    inputs.cand_count[4, 2] = 0
    inputs.cand_target[5, 2] = 3
    inputs.contact_cand[6, 1] = 1
    return model, inputs, expected(np.tile(np.array([3, -1, 0], np.int32), (7, 1)))


@pytest.mark.simulator
def test_invalid_forward():
    from neuron_sim.contact.core import resident_contact_origin as origin

    model, inputs, reference = malformed()
    check(execute(origin.build(model, forward=True), inputs), reference)


@pytest.mark.simulator
def test_duplicate_and_excess():
    from neuron_sim.contact.core import resident_contact_origin as origin

    model, inputs, _ = case(7, True)
    inputs.contact_cand[:3] = [[3, 2, 2], [3, 2, 0], [3, 3, 3]]
    inputs.ncon[:5] = [3, 1, 3, 4, -1]
    codes = inputs.contact_cand.copy()
    codes[:3] = [[3, -1, -1], [-1, -1, -1], [3, -1, -1]]
    codes[3:5] = -1
    check(execute(origin.build(model), inputs), expected(codes))


@pytest.mark.simulator
def test_fixed_slot_exchange():
    from neuron_sim.contact.core import resident_contact_origin as origin

    model, inputs, _ = case(1, False)
    inputs.contact_cand[0, 1:3] = inputs.contact_cand[0, 2:0:-1]
    check(execute(origin.build(model), inputs), expected(np.array([[3, -1, -1, 2]], np.int32)))


@pytest.mark.simulator
def test_empty_layout():
    from neuron_sim.contact.core import resident_contact_origin as origin

    model = loader.put_model(loader.compile_source('<mujoco/>'))
    inputs = SimpleNamespace(nenv=1, ncon=np.array([9], np.int32))
    check(execute(origin.build(model), inputs), dict(origin_count=np.zeros(1, np.int32)))


def hill():
    model = loader.put_model(loader.compile_source('''<mujoco>
      <asset><hfield name="terrain" nrow="101" ncol="201" size="10 5 1 .1"/></asset>
      <worldbody><geom type="hfield" hfield="terrain"/>
      <body><freejoint/><geom size=".04"/><geom size=".12"/></body></worldbody></mujoco>'''))
    sources = [(0, pair + 1, pair, local) for pair, width in enumerate((8, 32)) for local in range(width)]
    assert make_contact_layout(model).ncand == len(sources)
    codes = np.arange(40, dtype=np.int32)[None, :]
    return model, SimpleNamespace(nenv=1, ncon=np.array([40], np.int32), contact_cand=codes), expected(codes, sources)


@pytest.mark.simulator
def test_heightfield():
    from neuron_sim.contact.core import resident_contact_origin as origin

    model, inputs, reference = hill()
    check(execute(origin.build(model), inputs), reference)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['reverse', 'adjacent', 'tail', 'dropped'])
def test_detect_fault(fault, monkeypatch):
    from neuron_sim.contact.core import resident_contact_origin as origin

    model, inputs, reference = case(129, True)
    tables = origin._tables

    def corrupt(layout):
        records, keys = tables(layout)
        if fault == 'reverse':
            records[:, :2] = records[:, [1, 0]]
        else:
            records[:2] = records[[1, 0]]
        return records, keys

    if fault in ('reverse', 'adjacent'):
        monkeypatch.setattr(origin, '_tables', corrupt)
    elif fault == 'tail':
        inputs.contact_cand[128] = inputs.contact_cand[0]
        inputs.ncon[128] = inputs.ncon[0]
    else:
        assert inputs.cand_count[0, 1] and inputs.cand_target[0, 1] == -1
        inputs.contact_cand[0, 1] = 1
    actual = execute(origin.build(model), inputs)
    with pytest.raises(AssertionError):
        check(actual, reference)


def verify(tmp_path, sample, forward):
    from neuron_sim.contact.core import resident_contact_origin as origin

    model, inputs, reference = sample
    leaf = origin.build(model, forward=forward)
    tools = compiled.namespace()

    def launch(function, args):
        folder = tmp_path / f'batch{len(list(tmp_path.iterdir()))}'
        folder.mkdir()
        neff, outputs = tools['compile_trn2'](function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0
        return outputs

    check(execute(leaf, inputs, launch), reference)


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', ENVIRONMENTS)
@pytest.mark.parametrize('capped', [False, True])
def test_compiled_assembly(tmp_path, nenv, capped):
    verify(tmp_path, case(nenv, capped), forward=nenv in (7, 129))


@pytest.mark.compiled
@pytest.mark.parametrize('sample', [malformed, hill])
def test_compiled_boundaries(tmp_path, sample):
    verify(tmp_path, sample(), forward=sample is malformed)
