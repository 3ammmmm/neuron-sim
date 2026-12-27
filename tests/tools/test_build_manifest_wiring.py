"""The manifest's 'wired' flag follows the ways the Sim reaches an operator, and nothing else.

Each test writes a tiny package tree under tmp_path and runs ``tools/build_manifest.py``'s ``collect`` on it.
The script reads source with ``ast`` only, so the trees are never imported.
"""

import importlib.util
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / 'tools' / 'build_manifest.py'


@pytest.fixture(scope='module')
def tool():
    spec = importlib.util.spec_from_file_location('build_manifest_under_test', TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


def unit(name):
    return f'from neuron_sim.ops.operator import Operator\n\nOPERATOR = Operator(name={name!r}, summary="s.")\n'


def write(root, files):
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text))


def wired(tool, root, files):
    base = {
        'neuron_sim/__init__.py': '',
        'neuron_sim/ops/__init__.py': '',
        'neuron_sim/ops/operator.py': 'class Operator:\n    pass\n',
        'neuron_sim/sim.py': 'from neuron_sim.runtime import plan\n',
        'neuron_sim/runtime/__init__.py': '',
        'neuron_sim/runtime/plan.py': '',
        'neuron_sim/demo/__init__.py': '',
        'neuron_sim/demo/wiring/__init__.py': '',
    }
    write(root, {**base, **files})
    _, rows, problems = tool.collect(str(root))
    assert not problems
    return {name: row['wired'] for name, row in rows.items()}


def test_partial_of_a_named_call(tool, tmp_path):
    flags = wired(tool, tmp_path, {
        'neuron_sim/demo/solver.py': '''\
            from functools import partial
            from neuron_sim import ops

            def advance(sim):
                return partial(ops.run, 'demo_partial', device='cpu')(sim)
            ''',
        'neuron_sim/demo/demo_partial.py': unit('demo_partial'),
        'neuron_sim/demo/demo_other.py': unit('demo_other'),
    })
    assert flags == {'demo_partial': True, 'demo_other': False}


def test_forwarding_helper_of_another_module(tool, tmp_path):
    flags = wired(tool, tmp_path, {
        'neuron_sim/demo/solver.py': 'from neuron_sim.demo.wiring import query\n',
        'neuron_sim/demo/wiring/_glue.py': '''\
            from neuron_sim import ops

            def launch(name, sim):
                return ops.build(name, sim)
            ''',
        'neuron_sim/demo/wiring/query.py': '''\
            from neuron_sim.demo.wiring import _glue
            from neuron_sim.demo.wiring._glue import launch

            def run(sim):
                return _glue.launch('demo_helper', sim), launch('demo_direct', sim)
            ''',
        'neuron_sim/demo/demo_helper.py': unit('demo_helper'),
        'neuron_sim/demo/demo_direct.py': unit('demo_direct'),
        'neuron_sim/demo/demo_other.py': unit('demo_other'),
    })
    assert flags == {'demo_helper': True, 'demo_direct': True, 'demo_other': False}


def test_formatted_name_counts_only_step_rows(tool, tmp_path):
    flags = wired(tool, tmp_path, {
        'neuron_sim/demo/solver.py': '''\
            from neuron_sim.demo import demo_assemble
            from neuron_sim.runtime.attach import Stage

            OPERATORS = {
                'demo_assemble': Stage('step'),
                'demo_family_a': Stage('step'),
                'demo_family_b': Stage('standalone', reason='not in the step'),
            }
            ''',
        'neuron_sim/demo/demo_assemble.py': unit('demo_assemble') + textwrap.dedent('''\
            from neuron_sim import ops

            def stages(families):
                for family in families:
                    path = f'demo_family_{family}'
                    yield ops.locate(path, 'kernel')
            '''),
        'neuron_sim/demo/demo_family_a.py': unit('demo_family_a'),
        'neuron_sim/demo/demo_family_b.py': unit('demo_family_b'),
        'neuron_sim/demo/demo_family_c.py': unit('demo_family_c'),
    })
    assert flags == {'demo_assemble': True, 'demo_family_a': True, 'demo_family_b': False, 'demo_family_c': False}


def test_plan_segments_and_replaced_bindings(tool, tmp_path):
    flags = wired(tool, tmp_path, {
        'neuron_sim/runtime/plan.py': '''\
            def build(steps):
                def segment(name, stage):
                    steps.append((name, stage))
                segment('demo_segment', 'velocity')
            ''',
        'neuron_sim/demo/solver.py': 'from neuron_sim.demo import demo_base\n',
        'neuron_sim/demo/demo_base.py': unit('demo_base') + textwrap.dedent('''\
            from dataclasses import replace

            BINDING = None
            OTHER = replace(BINDING, segment='demo_replaced')
            '''),
        'neuron_sim/demo/demo_segment.py': unit('demo_segment'),
        'neuron_sim/demo/demo_replaced.py': unit('demo_replaced'),
        'neuron_sim/demo/demo_other.py': unit('demo_other') + "\nNOTE = 'demo_segment'\n",
    })
    assert flags == {'demo_base': True, 'demo_segment': True, 'demo_replaced': True, 'demo_other': False}


def test_randomize_and_reset_are_roots(tool, tmp_path):
    flags = wired(tool, tmp_path, {
        'neuron_sim/reset.py': 'def policy():\n    from neuron_sim.demo import demo_reset\n',
        'neuron_sim/randomize.py': 'from neuron_sim.demo import demo_draw\n',
        'neuron_sim/demo/demo_reset.py': unit('demo_reset'),
        'neuron_sim/demo/demo_draw.py': unit('demo_draw'),
        'neuron_sim/demo/demo_other.py': unit('demo_other'),
    })
    assert flags == {'demo_reset': True, 'demo_draw': True, 'demo_other': False}


def test_every_role_of_a_reached_unit_is_reached(tool, tmp_path):
    package = {
        'neuron_sim/demo/demo_stage/__init__.py': '''\
            from neuron_sim.ops.operator import Operator

            OPERATOR = Operator(name='demo_stage', summary='s.', kernel=('build',), static=('BINDING',))
            ''',
        'neuron_sim/demo/demo_stage/static.py': 'BINDING = None\n',
        'neuron_sim/demo/demo_stage/kernel.py': '''\
            def build():
                from neuron_sim.demo import demo_leaf
                return demo_leaf
            ''',
    }
    flags = wired(tool, tmp_path, {
        **package,
        'neuron_sim/demo/solver.py': 'from neuron_sim.demo.demo_stage.static import BINDING\n',
        'neuron_sim/demo/demo_leaf.py': unit('demo_leaf'),
        'neuron_sim/demo/demo_other.py': unit('demo_other'),
    })
    assert flags == {'demo_stage': True, 'demo_leaf': True, 'demo_other': False}
