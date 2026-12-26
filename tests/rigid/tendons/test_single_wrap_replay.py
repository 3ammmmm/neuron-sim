"""Replay a side-site switch with fixed endpoints and a single obstacle."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.tendons.tendon.static import BINDING, KERNEL_WRITES, MECHANICS_WRITES, PATH_WRITES, STAGES
from neuron_sim.rigid.tendons.tendon import reference as numpy_ref
from tests.support import compiled as compiled_support


@pytest.fixture(scope='module', params=['sphere', 'cylinder'])
def packet(request, tmp_path_factory):
    kind = request.param
    mjm = mujoco.MjModel.from_xml_string(f'''
        <mujoco><option jacobian="sparse"/><worldbody>
          <geom name="obstacle" type="{kind}" size=".5 1"/>
          <body mocap="true"><site name="side"/></body>
          <body><joint type="slide" axis="1 2 3"/><geom size=".01"/><site name="start" pos="-.5 1 -.25"/></body>
          <body><joint type="slide" axis="2 1 3"/><geom size=".01"/><site name="end" pos=".5 1 .25"/></body>
        </worldbody><tendon><spatial><site site="start"/><geom geom="obstacle" sidesite="side"/>
          <site site="end"/></spatial></tendon></mujoco>''')
    poses = [mujoco.MjData(mjm), mujoco.MjData(mjm)]
    for pose, side_y in zip(poses, [-1, 1], strict=True):
        pose.mocap_pos[0, 1] = side_y
    poses = testing.staged(mjm, poses, *STAGES)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, poses, model, np.float32)
    reference = numpy_ref.run(model, data)

    wrapped, direct = testing.staged(mjm, poses, 'mj_tendon')
    assert (wrapped.ten_wrapnum[0], direct.ten_wrapnum[0]) == (4, 2)
    assert reference.ten_length[0, 0] > reference.ten_length[1, 0]
    moments = np.empty((2, mjm.ntendon, mjm.nv))
    for matrix, pose in zip(moments, (wrapped, direct), strict=True):
        mujoco.mju_sparse2dense(matrix, pose.ten_J, mjm.ten_J_rownnz, mjm.ten_J_rowadr, mjm.ten_J_colind)
    expected = {'ten_length': np.stack([wrapped.ten_length, direct.ten_length]), 'ten_J': moments}
    expected.update({name: np.stack([getattr(wrapped, name), getattr(direct, name)]) for name in PATH_WRITES})
    check({name: getattr(reference, name) for name in KERNEL_WRITES}, expected)

    rows = np.arange(129) % 2
    binary = np.empty(mujoco.mj_sizeModel(mjm), np.uint8)
    mujoco.mj_saveModel(mjm, buffer=binary)
    fields = {'model_mjb': binary, **{name: getattr(data, name)[rows] for name in BINDING.reads},
              **{name: expected[name][rows] for name in KERNEL_WRITES}}
    path = tmp_path_factory.mktemp(kind) / 'packet.npz'
    np.savez(path, **fields)
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == fields.keys()
        for name, original in fields.items():
            array = archive[name]
            assert (array.dtype, array.shape) == (original.dtype, original.shape), name
            assert array.tobytes() == original.tobytes(), name
    return path


def check(actual, expected):
    testing.assert_fields(actual, expected, BINDING.segment, '*', np.float32)


def compiled(kernel, data, folder):
    compiler = compiled_support.fresh()
    chunks = {name: [] for name in KERNEL_WRITES}
    for index, inputs in enumerate(kernel.batches(data)):
        artifacts = folder / f'batch-{index}'
        artifacts.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, tile in zip(kernel.output_names, outputs, strict=True):
            chunks[name].append(tile.reshape(128 * kernel.G, *getattr(data, name).shape[1:]))
    return {name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()}


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('backend', ['nki', pytest.param('compiled', marks=pytest.mark.compiled)])
def test_frozen_paths(packet, backend, nenv, tmp_path, monkeypatch):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.tendons.tendon import kernel as tendon

    def forbidden(*args, **kwargs):
        pytest.fail('replay called the tendon reference')

    monkeypatch.setattr(numpy_ref, 'run', forbidden)
    with np.load(packet, allow_pickle=False) as archive:
        filename = 'model.mjb'
        mjm = mujoco.MjModel.from_binary_path(filename, {filename: archive['model_mjb'].tobytes()})
        model = loader.put_model(mjm).cast(np.float32)
        inputs = {name: archive[name][:nenv] for name in BINDING.reads}
        data = loader.make_data(model, nenv, np.float32).replace(**inputs)
        expected = {name: archive[name][:nenv] for name in KERNEL_WRITES}
    kernel = tendon.build(model, G=1)
    if backend == 'nki':
        with _testing.simulator_only():
            result = kernel.simulate(data)
        actual = {name: getattr(result, name) for name in KERNEL_WRITES}
    else:
        actual = compiled(kernel, data, tmp_path)
    path = tmp_path / f'{backend}.npz'
    np.savez(path, **actual)
    with np.load(path, allow_pickle=False) as saved:
        check(saved, expected)
        if nenv > 1:
            for name in MECHANICS_WRITES:
                with pytest.raises(AssertionError, match=f'{name}:'):
                    check({name: saved[name][1:2]}, {name: expected[name][:1]})
