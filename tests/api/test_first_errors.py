"""The errors a first-time user meets most name the input and say what to do.

A missing NKI toolchain on the simulator or trainium, a machine without a Trainium device, a shipped model
name given as a path, terms given as one name, an unknown term, an unsupported model feature and a missing
SciPy for nonconvex meshes. None of these tests needs the toolchain: the missing packages are faked.
"""

import os
import sys

import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.errors import DependencyError, DeviceError, InvalidArgumentError, OptionsError
from neuron_sim.sim import Sim, _unsupported

XML = """
<mujoco model="pendulum">
  <option timestep="0.005"/>
  <worldbody>
    <body name="pole" pos="0 0 1">
      <joint name="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0 0 -.5" size=".02"/>
    </body>
  </worldbody>
</mujoco>
"""


def _without(monkeypatch, *modules):
    """Make ``modules`` unimportable and drop the package modules that import them, for this test only."""
    for name in modules:
        monkeypatch.setitem(sys.modules, name, None)
    for name in ('neuron_sim.runtime.conv', 'neuron_sim.runtime.fused.fused_step'):
        monkeypatch.delitem(sys.modules, name, raising=False)
        package, _, attribute = name.rpartition('.')
        if package in sys.modules:
            monkeypatch.delattr(sys.modules[package], attribute, raising=False)


def test_simulator_without_nki_raises_toolchain_missing(monkeypatch):
    _without(monkeypatch, 'nki')
    sim = Sim(XML, device='simulator')
    with pytest.raises(ops.ToolchainMissing, match=r'pip install "\.\[simulator\]"') as caught:
        sim.step()
    message = str(caught.value)
    assert 'device="simulator"' in message and 'device="cpu"' in message
    assert isinstance(caught.value, ModuleNotFoundError)


def test_simulator_without_nki_and_substeps_raises_toolchain_missing(monkeypatch):
    _without(monkeypatch, 'nki')
    sim = Sim(XML, device='simulator')
    with ns.substeps(2), pytest.raises(ops.ToolchainMissing, match=r'pip install "\.\[simulator\]"'):
        sim.step()


def test_missing_kernel_runtime_module_stays_a_runtime_error(monkeypatch):
    # Not the toolchain: the package itself is broken, and the message says which module.
    monkeypatch.setitem(sys.modules, 'neuron_sim.runtime.conv', None)
    sim = Sim(XML, device='simulator')
    with pytest.raises(RuntimeError, match='the kernel runtime'):
        sim.step()


def test_trainium_without_device_raises_device_error(monkeypatch, tmp_path):
    from neuron_sim.runtime import device

    monkeypatch.setattr(device, '_DEVICE', tmp_path / 'neuron0')
    with pytest.raises(DeviceError, match='needs a Trainium instance') as caught:
        Sim(XML, device='trainium')
    message = str(caught.value)
    assert 'device="simulator"' in message and 'device="cpu"' in message
    assert '--require trainium' in message
    assert isinstance(caught.value, ValueError)


def test_trainium_without_nrtpy_raises_toolchain_missing(monkeypatch, tmp_path):
    from neuron_sim.runtime import device

    node = tmp_path / 'neuron0'
    node.touch()
    monkeypatch.setattr(device, '_DEVICE', node)
    monkeypatch.setattr(os, 'environ', os.environ.copy())
    monkeypatch.setitem(sys.modules, 'nrtpy', None)
    device._runtime.cache_clear()
    try:
        with pytest.raises(ops.ToolchainMissing, match=r'pip install "\.\[trn\]"') as caught:
            Sim(XML, device='trainium')
    finally:
        device._runtime.cache_clear()
    assert caught.value.name == 'nrtpy'
    assert 'device="simulator"' in str(caught.value)


@pytest.mark.parametrize('name', ['humanoid', 'arm'])
def test_shipped_model_name_points_to_asset(monkeypatch, tmp_path, name):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(InvalidArgumentError, match=rf"ns\.asset\('{name}'\)"):
        Sim(name)


def test_misspelt_model_name_suggests_the_close_asset(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(InvalidArgumentError, match=r"did you mean ns\.asset\('humanoid'\)") as caught:
        Sim('humanoit')
    assert "no file named 'humanoit'" in str(caught.value)


def test_missing_path_with_suffix_keeps_the_loader_error(tmp_path):
    with pytest.raises(ValueError) as caught:
        Sim(str(tmp_path / 'missing.xml'))
    assert not isinstance(caught.value, InvalidArgumentError)


@pytest.mark.parametrize('terms', ['noninertial_frame_load', ops.Use('noninertial_frame_load')],
                         ids=['name', 'use'])
def test_terms_given_as_one_item_is_refused_with_the_tuple(terms):
    sim = Sim(XML)
    with pytest.raises(OptionsError, match=r'terms is a tuple') as caught:
        sim.attach(ns.rigid.Options(terms=terms))
    assert f'terms=({terms!r},)' in str(caught.value)


@pytest.mark.parametrize('terms', ['cloth_seam_water', ops.Use('cloth_seam_water')], ids=['name', 'use'])
def test_cloth_terms_given_as_one_item_is_refused_not_split(terms):
    with pytest.raises(OptionsError, match=r'cloth Options\.terms: terms is a tuple'):
        ns.cloth.Options(None, None, terms=terms)


@pytest.mark.parametrize('terms', ['sph_heat_transport', ops.Use('sph_heat_transport')], ids=['name', 'use'])
def test_sph_terms_given_as_one_item_is_refused_not_split(terms):
    from neuron_sim.sph import solver

    with pytest.raises(OptionsError, match=r'sph Options\.terms: terms is a tuple'):
        solver._term_names(terms)


def test_unknown_term_is_an_options_error():
    sim = Sim(XML)
    with pytest.raises(OptionsError, match=r'rigid Options\.terms: ') as caught:
        sim.attach(ns.rigid.Options(terms=('noninertial_frame_lod',)))
    assert isinstance(caught.value, ValueError)


class _Unattached:
    """Options of ``topic`` whose own attach must never run: Sim.attach checks the terms before it."""

    def __init__(self, topic, terms):
        self.topic, self.terms = topic, terms

    def attach(self, sim):
        raise AssertionError(f'{self.topic} attach ran before its terms were checked')


_TOPICS = ('pbd', 'constraint', 'mpm', 'render', 'actuation', 'coupling', 'sph', 'fem', 'cable', 'sensors')


@pytest.mark.parametrize('topic', _TOPICS)
@pytest.mark.parametrize('one', [str, ops.Use], ids=['name', 'use'])
def test_every_topic_refuses_terms_given_as_one_item_before_its_attach(topic, one):
    item = one('noninertial_frame_load')
    with pytest.raises(OptionsError, match=rf'{topic} Options\.terms: terms is a tuple') as caught:
        Sim(XML).attach(_Unattached(topic, item))
    assert f'terms=({item!r},)' in str(caught.value)


@pytest.mark.parametrize('topic', _TOPICS)
def test_every_topic_refuses_an_unknown_term_before_its_attach(topic):
    with pytest.raises(OptionsError, match=rf"{topic} Options\.terms: no operator named 'no_such_term'"):
        Sim(XML).attach(_Unattached(topic, ('no_such_term',)))


@pytest.mark.parametrize('terms', [(3,), (ops.Use(5),)], ids=['int', 'use-int'])
def test_term_that_is_not_a_name_is_an_invalid_type_error(terms):
    from neuron_sim.errors import InvalidTypeError

    with pytest.raises(InvalidTypeError, match=r'rigid Options\.terms: ') as caught:
        Sim(XML).attach(ns.rigid.Options(terms=terms))
    assert isinstance(caught.value, TypeError)


@pytest.mark.parametrize('make', [
    lambda terms: ns.constraint.Options(terms=terms),
    lambda terms: ns.coupling.Options(terms=terms),
    lambda terms: ns.render.Options(terms=terms),
], ids=['constraint', 'coupling', 'render'])
@pytest.mark.parametrize('one', [str, ops.Use], ids=['name', 'use'])
def test_options_that_read_terms_when_made_refuse_one_item(make, one):
    with pytest.raises(OptionsError, match=r' Options\.terms: terms is a tuple'):
        make(one('pathtrace_frames'))


def test_unknown_mpm_term_is_an_options_error():
    from neuron_sim.mpm import solver

    with pytest.raises(OptionsError, match=r"mpm Options\.terms: no operator named 'mpm_no_such'"):
        solver._canonical('mpm_no_such')


def test_trainium_with_placeholder_nrtpy_raises_toolchain_missing(monkeypatch, tmp_path):
    import types

    from neuron_sim.runtime import device

    node = tmp_path / 'neuron0'
    node.touch()
    monkeypatch.setattr(device, '_DEVICE', node)
    monkeypatch.setattr(os, 'environ', os.environ.copy())
    monkeypatch.setitem(sys.modules, 'nrtpy', types.ModuleType('nrtpy'))
    device._runtime.cache_clear()
    try:
        with pytest.raises(ops.ToolchainMissing, match=r'pip install "\.\[trn\]"') as caught:
            Sim(XML, device='trainium')
    finally:
        device._runtime.cache_clear()
    assert caught.value.name == 'nrtpy'
    assert 'not the Neuron runtime' in str(caught.value)


@pytest.mark.parametrize(('text', 'advice'), [
    ('nplastic', 'remove the plastic joint settings'),
    ('nplugin', 'remove the <plugin> elements'),
    ('actuator_trntype SO3', 'tendon or site transmission'),
    ('actuator_gaintype USER', 'fixed or affine gain'),
    ('integrate_implicit: cable or plastic tendon damping (tendon 0)', '<flag damper="disable"/>'),
    ('integrate_implicit: polynomial or actuator-sourced damping', 'integrator="Euler"'),
    ('integrate_implicit: actuator gain/bias 3/0', 'integrator="Euler"'),
    ('integrate_implicit: delayed actuator input', 'ns.rigid.Options(integrator="euler")'),
    ('integrate_implicit: invalid muscle length range', 'integrator="Euler"'),
])
def test_unsupported_feature_says_what_to_do(text, advice):
    error = _unsupported(NotImplementedError(text))
    message = str(error)
    assert advice in message
    assert message.endswith(text)


def test_nonconvex_without_scipy_names_the_mesh_extra(monkeypatch):
    from neuron_sim.contact.wiring import nonconvex_mesh

    def locate(name, role):
        raise ModuleNotFoundError("No module named 'scipy'", name='scipy')

    monkeypatch.setattr(nonconvex_mesh.ops, 'locate', locate)
    with pytest.raises(DependencyError, match=r'pip install "\.\[mesh\]"') as caught:
        nonconvex_mesh.build_model(XML, True)
    assert isinstance(caught.value, ImportError)
    assert 'nonconvex' in str(caught.value)
