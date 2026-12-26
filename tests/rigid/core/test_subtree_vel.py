# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/smooth_test.py (MuJoCo 4.1.0).
# Changes: seeded batches in both precisions.
"""Subtree momentum against MuJoCo C, then the kernel against the reference.

The third part replays a frozen right-hip perturbation without staging physics in the worker.
The last part checks subtree momentum and per-build trn2 allocations without a device.
"""

import copy
import subprocess
import sys
from dataclasses import dataclass, replace
from math import prod
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.rigid.core.subtree_vel import reference as subtree_vel
from neuron_sim.rigid.core.subtree_vel.static import BINDING
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
def test_kicked_subtree_vel(dtype, name):
    mjm = testing.model(name)
    states = testing.states(mjm, 3, 56)
    for source in states:
        mujoco.mj_step(mjm, source, 10)
        mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, states, model, dtype)
    for field in subtree_vel.BINDING.writes:
        getattr(data, field).fill(np.nan)
    result = subtree_vel.run(model, data)
    for source in states:
        mujoco.mj_subtreeVel(mjm, source)
    for field in subtree_vel.BINDING.writes:
        want = np.stack([getattr(source, field) for source in states])
        testing.assert_fields({field: getattr(result, field)}, {field: want}, "subtree_vel", name, dtype)
        assert np.isnan(getattr(data, field)).all()


@pytest.mark.simulator
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
@pytest.mark.parametrize(("nenv", "group"), [(1, 1), (7, 2), (129, 1)])
def test_kernel_vs_reference(name, nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference("subtree_vel", name, nenv, group, 340)


@pytest.mark.simulator
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
def test_padding(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding("subtree_vel", name)


@pytest.mark.compiled
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
def test_compile(name):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles("subtree_vel", name) > 0


@pytest.mark.compiled
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
def test_compiled_program(name, tmp_path):
    from neuron_sim.rigid.core.subtree_vel import kernel as subtree_vel
    from tests.support import kernel_contract_checks as _testing

    compiler = compiled_support.fresh()
    model, data = _testing.fixture("subtree_vel", name, 7, 7)
    kernel = subtree_vel.build(model)
    expected = launcher.run_segment(model, data, kernel.segment, device="reference")
    neff, outputs = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                          artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert neff is not None
    want = {field: getattr(expected, field) for field in kernel.writes}
    got = {field: array[:data.nenv, 0] for field, array in zip(kernel.writes, outputs, strict=True)}
    _testing.assert_kernel_fields(kernel.segment, name, got, want)


@pytest.mark.simulator
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
@pytest.mark.parametrize("group", [1, 4])
def test_capacity(name, group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity("subtree_vel", name, group) > 0


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    folder = tmp_path_factory.mktemp("subtree_vel")
    mjm = testing.model("humanoid")
    baseline = mujoco.MjData(mjm)
    baseline.qvel[mjm.joint("hip_y_left").dofadr] = -0.75
    moving = copy.copy(baseline)
    moving.qvel[mjm.joint("hip_y_right").dofadr] = 2.0
    before = testing.staged(mjm, [moving, baseline], "mj_fwdPosition", "mj_comVel")
    after = testing.staged(mjm, before, "mj_subtreeVel")
    data = loader.put_data(mjm, before, loader.put_model(mjm), np.float32)
    binary = np.empty(mujoco.mj_sizeModel(mjm), np.uint8)
    mujoco.mj_saveModel(mjm, buffer=binary)
    order = np.arange(129) % 2
    order[-1] = 1
    np.savez(folder / "entry.npz", mjb=binary, **{name: getattr(data, name)[order] for name in BINDING.reads})
    np.savez(folder / "reference.npz", **{
        name: np.stack([getattr(row, name) for row in after])[order] for name in BINDING.writes})
    return folder


def restore(path, nenv):
    with np.load(path, allow_pickle=False) as entry:
        assert set(entry.files) == {"mjb", *BINDING.reads}
        mjm = mujoco.MjModel.from_binary_path("branch.mjb", {"branch.mjb": entry["mjb"].tobytes()})
        model = loader.put_model(mjm)
        data = loader.make_data(model, nenv, np.float32).replace(**{name: entry[name][:nenv] for name in BINDING.reads})
    return mjm, model, data


def test_reference_branch_response(packet):
    mjm, _, data = restore(packet / "entry.npz", 2)
    leg = [mjm.body(part + "_right").id for part in ("thigh", "shin", "foot")]
    ancestor = mjm.body("pelvis").id
    assert mjm.body_parentid[leg[0]] == ancestor == mjm.body_parentid[mjm.body("thigh_left").id]
    for name in BINDING.reads:
        moving, baseline = getattr(data, name)
        changed = (moving != baseline).reshape(mjm.nbody, -1).any(axis=1)
        np.testing.assert_array_equal(np.flatnonzero(changed), leg if name == "cvel" else [], err_msg=name)
    affected = leg.copy()
    while ancestor:
        affected.append(ancestor)
        ancestor = mjm.body_parentid[ancestor]
    with np.load(packet / "reference.npz", allow_pickle=False) as reference:
        assert set(reference.files) == set(BINDING.writes)
        for name in BINDING.writes:
            moving, baseline = reference[name][:2]
            assert baseline[mjm.body("thigh_left").id].any(), name
            changed = (moving != baseline).any(axis=1)
            np.testing.assert_array_equal(np.flatnonzero(changed), sorted([0, *affected]), err_msg=name)


def replay(path, destination, backend, nenv):
    from neuron_sim.rigid.core.subtree_vel import kernel as subtree_vel
    from tests.support import kernel_contract_checks as _testing

    _, model, data = restore(path, nenv)
    kernel = subtree_vel.build(model, G=1)
    if backend == "nki":
        with _testing.simulator_only():
            output = kernel.simulate(data)
        fields = {name: getattr(output, name) for name in kernel.writes}
    else:
        assert backend == "compiled"
        compile_trn2 = compiled_support.namespace()["compile_trn2"]
        chunks = {name: [] for name in kernel.writes}
        for batch, inputs in enumerate(kernel.batches(data)):
            artifacts = destination.parent / f"batch-{batch}"
            artifacts.mkdir()
            neff, outputs = compile_trn2(kernel.function, *inputs, artifacts_dir=str(artifacts), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            for name, output in zip(kernel.writes, outputs, strict=True):
                chunks[name].append(output[:, 0])
        fields = {name: np.concatenate(parts)[:nenv] for name, parts in chunks.items()}
    np.savez(destination, **fields)


@pytest.mark.parametrize("backend", [pytest.param("nki", marks=pytest.mark.simulator),
                                     pytest.param("compiled", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_frozen_replay(packet, tmp_path, backend, nenv):
    from tests.support import kernel_contract_checks as _testing

    result = tmp_path / "outputs.npz"
    command = ("import sys; from pathlib import Path; "
               "from tests.rigid.core.test_subtree_vel import replay; "
               "replay(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))")
    subprocess.run([sys.executable, "-c", command,
                    str(packet / "entry.npz"), str(result), backend, str(nenv)],
                   cwd=Path(__file__).resolve().parents[3], check=True)
    with np.load(result, allow_pickle=False) as actual, np.load(packet / "reference.npz", allow_pickle=False) as ref:
        expected = {name: ref[name][:nenv].astype(np.float32) for name in BINDING.writes}
        _testing.assert_kernel_fields(BINDING.segment, "humanoid", actual, expected)


@pytest.mark.simulator
def test_missing_branch_edge_fails_at_pelvis(packet, monkeypatch):
    from neuron_sim.rigid.core.subtree_vel import kernel as subtree_vel
    from tests.support import kernel_contract_checks as _testing

    mjm, model, data = restore(packet / "entry.npz", 2)
    child, parent = mjm.body("thigh_right").id, mjm.body("pelvis").id
    levels = tuple(subtree_vel.conv.for_levels_up(model))
    monkeypatch.setattr(subtree_vel.conv, "for_levels_up", lambda model: (ids[ids != child] for ids in levels))
    with _testing.simulator_only():
        output = subtree_vel.build(model).simulate(data)
    with np.load(packet / "reference.npz", allow_pickle=False) as reference:
        for name in BINDING.writes:
            actual = getattr(output, name)
            expected = reference[name][:2].astype(np.float32)
            _testing.assert_kernel_fields(BINDING.segment, "humanoid", {name: actual[:, child]},
                                          {name: expected[:, child]})
            with pytest.raises(AssertionError, match=f"^{name}:"):
                _testing.assert_kernel_fields(BINDING.segment, "humanoid", {name: actual[:1, parent]},
                                              {name: expected[:1, parent]})


subtree_vel_model_compile_preflight_packet = packet
MODELS = ("pendula", "humanoid")


def _inputs(name, folder):
    if name == "humanoid":
        mjm, model, data = restore(folder / "entry.npz", 129)
        with np.load(folder / "reference.npz") as reference:
            expected = {field: reference[field] for field in BINDING.writes}
        return mjm, model, data, expected, mjm.body("thigh_right").id, mjm.body("thigh_left").id

    mjm = testing.model(name)
    root, control = 8, 17
    rows = [mujoco.MjData(mjm) for _ in range(2)]
    for row in rows:
        row.qvel[mjm.jnt_dofadr[mjm.body_jntadr[control]]] = -0.75
    rows[0].qvel[mjm.jnt_dofadr[mjm.body_jntadr[root]]] = 2.0
    before = testing.staged(mjm, rows, "mj_fwdPosition", "mj_comVel")
    after = testing.staged(mjm, before, "mj_subtreeVel")
    order = np.arange(129) % 2
    order[-1] = 1
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, [before[index] for index in order], model, np.float32)
    expected = {field: np.stack([getattr(row, field) for row in after])[order] for field in BINDING.writes}
    return mjm, model, data, expected, root, control


def _response(values, bodies):
    changed = (values[0] != values[1]).reshape(values.shape[1], -1).any(axis=1)
    np.testing.assert_array_equal(np.flatnonzero(changed), sorted(bodies))


@dataclass(frozen=True)
class Artifact:
    function: object
    path: Path
    slots: int
    stats: dict


def _compile(function, inputs, folder, slots):
    from neuron_sim.runtime import device

    folder.mkdir(parents=True)
    compile_trn2 = compiled_support.namespace()["compile_trn2"]
    compile_neff = compile_trn2.__globals__["_compile_bir_to_neff"]

    def observe(graph, options, tensors):
        args = (*options.neuronx_cc_args, "--internal-print-after=coloring_allocator_sb")
        program = compile_neff(graph, replace(options, neuronx_cc_args=args), tensors)
        assert program.target == "trn2" and options.enable_simulation
        assert Path(program.neff_path) == folder / "kernel.neff"
        ports = ("cvel", "position", "matrix", "com")
        assert [(spec.name, tuple(spec.shape), str(spec.dtype)) for spec in program.input_specs] == [
            (port, value.shape, "float32") for port, value in zip(ports, inputs, strict=True)]
        assert [(tuple(spec.shape), str(spec.dtype)) for spec in program.output_specs] == [
            (inputs[1].shape, "float32")] * len(BINDING.writes)
        return program

    # The build runs without a device whether or not the machine has one: compiled outputs come from the
    # instruction simulator, and opening the Neuron runtime would mean the run reached a NeuronCore.
    no_runtime = AssertionError("the compiled build opened the Neuron runtime")
    with (patch.dict(compile_trn2.__globals__, _compile_bir_to_neff=observe),
          patch.object(device, "_runtime", side_effect=no_runtime)):
        path, outputs = compile_trn2(function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(path) == folder / "kernel.neff"
    return Artifact(function, Path(path), slots, resources(folder)), outputs


def _run(name, model, data, expected, folder):
    import nki

    from neuron_sim.rigid.core.subtree_vel import kernel as subtree_vel
    from tests.support import kernel_contract_checks as _testing

    calls = []
    simulate = nki.simulate

    def capture(function):
        def launch(*inputs):
            calls.append((function, inputs))
            return simulate(function)(*inputs)

        return launch

    numpy_ref = launcher.run_segment(model, data, BINDING.segment, device="reference")
    with _testing.simulator_only(), patch.object(nki, "simulate", capture):
        kernel = subtree_vel.build(model, G=1)
        result = kernel.simulate(data)
    assert (kernel.segment, kernel.reads, kernel.writes) == (BINDING.segment, BINDING.reads, BINDING.writes)
    assert kernel.G == 1 and kernel.sbuf_peak == subtree_vel.sbuf_bytes(model)
    assert len(calls) == 2
    artifacts = []
    chunks = {field: [] for field in BINDING.writes}
    for batch, (function, inputs) in enumerate(calls):
        assert function is kernel.function
        indices = np.arange(128) + 128 * batch
        indices[indices >= data.nenv] = 0
        for field, value in zip(BINDING.reads, inputs, strict=True):
            assert value.dtype == np.float32
            np.testing.assert_array_equal(value, getattr(data, field)[indices, None], err_msg=field)
        artifact, outputs = _compile(function, inputs, folder / str(batch), kernel.sbuf_peak)
        artifacts.append(artifact)
        for field, value in zip(BINDING.writes, outputs, strict=True):
            assert value.shape == (128, 1, model.nbody, 3) and value.dtype == np.float32
            chunks[field].append(value[:, 0])
    simulated = {field: getattr(result, field) for field in BINDING.writes}
    compiled = {field: np.concatenate(parts)[:data.nenv] for field, parts in chunks.items()}
    reference = {field: value.astype(np.float32) for field, value in expected.items()}
    for actual in (simulated, compiled):
        testing.assert_fields(actual, expected, BINDING.segment, name, np.float32)
        _testing.assert_kernel_fields(BINDING.segment, name, actual, reference)
        _testing.assert_kernel_fields(BINDING.segment, name, actual,
                                      {field: getattr(numpy_ref, field) for field in BINDING.writes})
    return kernel, artifacts, (simulated, compiled)


@pytest.fixture(scope="module", params=[MODELS, MODELS[::-1]], ids=["forward", "reverse"])
def builds(request, subtree_vel_model_compile_preflight_packet, tmp_path_factory):
    from neuron_sim.rigid.core.subtree_vel import kernel as subtree_vel

    records = {}
    for name in request.param:
        mjm, model, data, expected, root, control = _inputs(name, subtree_vel_model_compile_preflight_packet)
        folder = tmp_path_factory.mktemp(name)
        with patch.object(subtree_vel, "emit", wraps=subtree_vel.emit) as emit:
            kernel, artifacts, original = _run(name, model, data, expected, folder / "original")
        emit.assert_called_once()
        context, built_model, _ = emit.call_args.args
        assert built_model is model
        slots = context.slot_bytes
        assert slots == 4 * sum(prod(shape[1:]) for shape in context.shapes)
        assert kernel.sbuf_peak == slots
        descendants = {root}
        for body, parent in enumerate(mjm.body_parentid):
            if parent in descendants:
                descendants.add(body)
        affected = descendants.copy()
        while root:
            root = mjm.body_parentid[root]
            affected.add(root)
        for field in BINDING.reads:
            _response(getattr(data, field), descendants if field == "cvel" else [])
        for value in expected.values():
            _response(value, affected)
            assert control not in affected and value[1, control].any()

        velocity = data.cvel.copy()
        velocity[-1] = velocity[0]
        changed = data.replace(cvel=velocity)
        reference = {field: value.copy() for field, value in expected.items()}
        for value in reference.values():
            value[-1] = value[0]
        repeat, extra, modified = _run(name, model, changed, reference, folder / "modified")
        assert repeat is kernel
        records[name] = kernel, artifacts + extra, original, modified, affected
    return records


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize("name", MODELS)
def test_model_artifacts(builds, name):
    from neuron_sim.runtime import conv as _conv

    kernel, artifacts, *_ = builds[name]
    paths = [item.path for _, group, *_ in builds.values() for item in group]
    assert len(set(paths)) == len(paths) == 8
    for item in artifacts:
        assert item.function is kernel.function
        assert item.stats == resources(item.path.parent)
        assert item.path.stat().st_size == item.stats["neff_bytes"] > 0
        assert 0 < item.stats["sbuf_bytes_per_partition"] <= item.slots == kernel.sbuf_peak <= _conv.CAPACITY


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize("name", MODELS)
def test_tail_only_response(builds, name):
    _, _, original, modified, affected = builds[name]
    for before, after in zip(original, modified, strict=True):
        for field in BINDING.writes:
            _response(before[field], affected)
            np.testing.assert_array_equal(before[field][:-1], after[field][:-1])
            _response(np.stack((before[field][-1], after[field][-1])), affected)


@pytest.mark.simulator
@pytest.mark.parametrize("name", MODELS)
def test_reject_swapped_environments(subtree_vel_model_compile_preflight_packet, name):
    from neuron_sim.rigid.core.subtree_vel import kernel as subtree_vel
    from tests.support import kernel_contract_checks as _testing

    _, model, data, expected, *_ = _inputs(name, subtree_vel_model_compile_preflight_packet)
    order = np.arange(data.nenv)
    order[[0, -1]] = order[[-1, 0]]
    swapped = data.replace(**{field: getattr(data, field)[order] for field in BINDING.reads})
    with _testing.simulator_only():
        result = subtree_vel.build(model).simulate(swapped)
    for field, reference in expected.items():
        actual = getattr(result, field)
        testing.assert_fields({field: actual}, {field: reference[order]}, BINDING.segment, name, np.float32)
        for index in (0, -1):
            with pytest.raises(AssertionError, match=f"^{field}:"):
                testing.assert_fields({field: actual[index]}, {field: reference[index]},
                                      BINDING.segment, name, np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("size", [1, 7])
def test_small_batches(name, size):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(BINDING.segment, name, size, 1, 76)
