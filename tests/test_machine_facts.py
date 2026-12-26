"""The machine facts chip tests put in their reports: target, versions, and the skips when they are not known.

Every test replaces the product name file and the environment, so the results do not depend on this machine.
No toolchain and no device are needed.
"""

import json

import pytest

from tests.support import machine


@pytest.fixture
def host(monkeypatch, tmp_path):
    """A fake machine: write ``host.product`` to set the product name; no image file and no target override."""
    product = tmp_path / 'product_name'
    monkeypatch.setattr(machine, 'PRODUCT_NAME', product)
    monkeypatch.delenv(machine.IMAGE_VARIABLE, raising=False)
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')     # set by the runtime; must not be read
    return product


@pytest.mark.parametrize('name, target', [
    ('trn2.48xlarge\n', 'trn2'),
    ('trn2u.48xlarge', 'trn2'),
    ('trn1n.32xlarge', 'trn1'),
    ('trn3.48xlarge', 'trn3'),
    ('c7i.4xlarge', 'unknown'),
    ('', 'unknown'),
])
def test_the_target_comes_from_the_product_name(host, name, target):
    host.write_text(name)
    facts = machine.image()
    assert facts['target'] == target
    assert facts['source'] == 'installed packages'
    assert set(facts['versions']) == set(machine.VERSION_KEYS)


def test_without_a_product_name_the_target_is_unknown(host):
    assert not host.exists()
    assert machine.image()['target'] == 'unknown'
    assert machine.product_name() == 'unknown'


def test_a_wanted_target_skips_when_the_target_is_unknown(host):
    with pytest.raises(pytest.skip.Exception, match=machine.IMAGE_VARIABLE):
        machine.image(target='trn2')


def test_a_wanted_target_skips_on_another_machine(host):
    host.write_text('trn1.32xlarge')
    with pytest.raises(pytest.skip.Exception, match='this machine is trn1'):
        machine.image(target='trn2')


def test_a_wanted_target_passes_on_its_machine(host):
    host.write_text('trn2.48xlarge')
    assert machine.image(target='trn2')['target'] == 'trn2'


def test_the_image_file_gives_target_and_versions(host, monkeypatch, tmp_path):
    path = tmp_path / 'image.json'
    path.write_text(json.dumps({'target': 'trn2', 'versions': {'nki': '0.8.1', 'aws-neuronx-runtime-lib': '2.30'}}))
    monkeypatch.setenv(machine.IMAGE_VARIABLE, str(path))
    facts = machine.image(target='trn2')
    assert facts['source'] == str(path)
    assert facts['versions']['nki'] == '0.8.1'
    assert facts['versions']['aws-neuronx-runtime-lib'] == '2.30'
    assert facts['versions']['nrtpy'] == 'unknown'


def test_an_image_file_without_a_target_uses_the_product_name(host, monkeypatch, tmp_path):
    host.write_text('trn2.48xlarge')
    path = tmp_path / 'image.json'
    path.write_text(json.dumps({'versions': {}}))
    monkeypatch.setenv(machine.IMAGE_VARIABLE, str(path))
    assert machine.image()['target'] == 'trn2'


def test_an_unreadable_image_file_skips(host, monkeypatch, tmp_path):
    monkeypatch.setenv(machine.IMAGE_VARIABLE, str(tmp_path / 'missing.json'))
    with pytest.raises(pytest.skip.Exception, match='cannot be read'):
        machine.image()


def test_visible_cores_skips_without_the_variable(monkeypatch):
    monkeypatch.delenv(machine.CORES_VARIABLE, raising=False)
    with pytest.raises(pytest.skip.Exception, match=machine.CORES_VARIABLE):
        machine.visible_cores()
    monkeypatch.setenv(machine.CORES_VARIABLE, '0-1')
    assert machine.visible_cores() == '0-1'
