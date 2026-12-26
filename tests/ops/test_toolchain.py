"""The toolchain check: real Neuron packages pass, PyPI placeholders and missing packages are named.

Every test replaces the package metadata and the module finder with a fake machine, so the results do
not depend on what is installed here. No toolchain and no device are needed.
"""

import json
from types import SimpleNamespace

import pytest

from neuron_sim.ops import registry, toolchain


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """A fake machine: ``versions`` maps distribution names to versions, ``found`` holds import names
    the finder sees without metadata, and ``node`` is a device node path that does not exist yet."""
    versions, found = {}, set()

    def version(dist):
        if dist in versions:
            return versions[dist]
        raise toolchain.importlib.metadata.PackageNotFoundError(dist)

    def find_spec(name, package=None):
        return SimpleNamespace(name=name) if name in found else None

    node = tmp_path / 'neuron0'
    monkeypatch.setattr(toolchain.importlib.metadata, 'version', version)
    monkeypatch.setattr(toolchain.importlib.util, 'find_spec', find_spec)
    monkeypatch.setattr(toolchain, 'DEVICE_NODE', str(node))
    return SimpleNamespace(versions=versions, found=found, node=node)


def _real(machine):
    """Install the real releases on the fake machine."""
    machine.versions.update({'nki': '0.8.1', 'neuronx-cc': '2.29.16866.0', 'nrtpy': '2.36.8'})


@pytest.mark.parametrize('text, expected', [
    ('0.8.0', (0, 8, 0)),
    ('1.0.post1', (1, 0)),
    ('2.29.16866.0', (2, 29, 16866, 0)),
    ('0.1', (0, 1)),
    ('', ()),
    ('0.8.0rc1', (0, 8, 0)),
])
def test_version_tuple_reads_the_leading_integers(text, expected):
    assert toolchain.version_tuple(text) == expected


def test_the_floors_exclude_the_placeholders_and_admit_the_real_releases():
    placeholders = {'nki': '0.1', 'neuronxcc': '1.0.post1', 'nrtpy': '0.0.1'}
    real = {'nki': '0.8.0', 'neuronxcc': '2.29.16866.0', 'nrtpy': '2.36.8'}
    for module, (_, floor) in toolchain.PACKAGES.items():
        assert toolchain.version_tuple(placeholders[module]) < toolchain.version_tuple(floor)
        assert toolchain.version_tuple(real[module]) >= toolchain.version_tuple(floor)


def test_a_placeholder_is_named_with_the_floor_and_the_index(machine):
    machine.versions['nki'] = '0.1'
    text = toolchain.problem('nki')
    assert text.startswith('nki 0.1 is installed')
    assert '0.8.0' in text
    assert 'placeholder' in text
    assert toolchain.NEURON_INDEX in text
    assert not toolchain.usable('nki')


def test_a_release_at_or_above_the_floor_is_usable(machine):
    _real(machine)
    for module in toolchain.PACKAGES:
        assert toolchain.problem(module) is None
        assert toolchain.usable(module)
    machine.versions['nki'] = '0.8.0'
    assert toolchain.problem('nki') is None


def test_a_package_that_is_not_there_is_not_installed(machine):
    text = toolchain.problem('nrtpy')
    assert 'nrtpy is not installed' in text
    assert toolchain.NEURON_INDEX in text
    assert toolchain.installed('nrtpy') is None


def test_a_module_found_without_metadata_is_accepted(machine):
    machine.found.add('nki')
    assert toolchain.problem('nki') is None
    assert toolchain.usable('nki')


def test_installed_reads_the_distribution_of_an_import_name(machine):
    machine.versions['neuronx-cc'] = '2.29.16866.0'
    assert toolchain.installed('neuronxcc') == '2.29.16866.0'
    machine.versions['numpy'] = '2.2.0'
    assert toolchain.installed('numpy') == '2.2.0'


def test_problems_lists_only_the_packages_that_cannot_be_used(machine):
    machine.versions.update({'nki': '0.8.1', 'nrtpy': '0.0.1'})
    found = toolchain.problems(('nki', 'nrtpy'))
    assert found == [toolchain.problem('nrtpy')]
    assert found[0].startswith('nrtpy 0.0.1 is installed')
    assert toolchain.problems(()) == []


def test_a_name_outside_the_toolchain_is_rejected():
    with pytest.raises(ValueError, match='numpy'):
        toolchain.problem('numpy')


def test_install_command_names_the_extra_and_the_index():
    simulator = toolchain.install_command('simulator')
    assert simulator.startswith('pip install ".[simulator]" ')
    assert f'--extra-index-url {toolchain.NEURON_INDEX}' in simulator
    assert toolchain.install_command('trainium').startswith('pip install ".[trn]" ')
    reference = toolchain.install_command('reference')
    assert reference.startswith('pip install . ')
    assert toolchain.NEURON_INDEX not in reference
    for device in ('reference', 'simulator', 'trainium'):
        command = toolchain.install_command(device)
        assert 'neuron_sim' not in command              # the package is installed from the checkout
        assert 'docs/install.md' in command
    with pytest.raises(ValueError, match='gpu'):
        toolchain.install_command('gpu')


def test_report_lists_every_entry_in_order(machine):
    machine.versions['nki'] = '0.1'
    facts = toolchain.report()
    assert list(facts) == ['python', 'numpy', 'mujoco', 'scipy', 'neuron_sim', 'nki', 'neuronx-cc', 'nrtpy',
                           'device_node', 'devices']
    assert facts['neuron_sim'] is None
    assert facts['nki'] == {'version': '0.1', 'minimum': '0.8.0', 'problem': toolchain.problem('nki')}
    assert facts['nrtpy']['version'] is None
    assert facts['device_node'] is False
    assert list(facts['devices']) == ['reference', 'simulator', 'trainium']
    assert facts['devices']['reference'] == 'ready'
    assert facts['devices']['simulator'] == toolchain.problem('nki')
    assert 'no Trainium device' in facts['devices']['trainium']
    json.dumps(facts)


def test_report_with_the_real_toolchain_and_a_device_node_is_ready_everywhere(machine):
    _real(machine)
    machine.node.write_text('')
    facts = toolchain.report()
    assert facts['device_node'] is True
    assert facts['devices'] == {'reference': 'ready', 'simulator': 'ready', 'trainium': 'ready'}


def test_trainium_without_a_device_node_is_not_ready(machine):
    _real(machine)
    facts = toolchain.report()
    assert facts['devices']['simulator'] == 'ready'
    assert facts['devices']['trainium'] == f'no Trainium device ({machine.node} not found)'


def test_require_fails_with_a_placeholder_and_prints_the_install_command(machine, capsys):
    machine.versions['nki'] = '0.1'
    assert toolchain.main(['--require', 'simulator']) == 1
    captured = capsys.readouterr()
    assert toolchain.install_command('simulator') in captured.err
    assert toolchain.problem('nki') in captured.err


def test_require_passes_when_the_toolchain_is_usable(machine, capsys):
    _real(machine)
    assert toolchain.main(['--require', 'simulator']) == 0
    assert toolchain.main(['--require', 'reference']) == 0
    assert capsys.readouterr().err == ''


def test_json_output_is_the_report(machine, capsys):
    _real(machine)
    assert toolchain.main(['--json']) == 0
    assert json.loads(capsys.readouterr().out) == toolchain.report()


def test_plain_output_has_one_line_per_entry(machine, capsys):
    machine.versions['nki'] = '0.1'
    assert toolchain.main([]) == 0
    out = capsys.readouterr().out
    assert 'nki 0.1 (minimum 0.8.0): nki 0.1 is installed' in out
    assert 'device reference: ready' in out
    assert 'device node' in out


def test_the_registry_names_a_placeholder_and_how_to_install(machine):
    machine.versions['nki'] = '0.1'
    text = registry._toolchain_text('x', 'kernel', ModuleNotFoundError(name='nki.language'))
    assert text.startswith('x: the kernel role is NKI code')
    assert toolchain.problem('nki') in text
    assert toolchain.NEURON_INDEX in text
    assert text.endswith('Install: ' + toolchain.install_command('simulator'))


def test_the_registry_points_runtime_packages_at_the_trainium_extra(machine):
    text = registry._toolchain_text('x', 'static', ModuleNotFoundError(name='nrtpy'))
    assert 'nrtpy is not installed' in text
    assert text.endswith('Install: ' + toolchain.install_command('trainium'))


def test_the_registry_watches_the_same_packages_as_the_check():
    assert set(registry._TOOLCHAIN) == set(toolchain.PACKAGES)
