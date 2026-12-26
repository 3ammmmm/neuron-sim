"""tools/release_run/cpu_full.sh and chip_day.sh: syntax, step order, options of the tools they call, --help.

The scripts are read as text. The step names are the first argument of every ``rr_step`` and ``rr_skip`` call, in
the order they appear (a step written once as ``rr_step`` and once as ``rr_skip`` in an if/else counts once).
The options passed to ``tools.bench.bench``, ``tools.bench.mujoco_baseline`` and
``tools.release_run.pathtrace_timing`` are compared with the options their parsers declare, so a renamed option
fails here and not on the chip day. The default node id of the first G=2 test must resolve statically.

The shell tests run ``bash -n`` and ``--help`` only: ``--help`` returns before the results folder is made and
before anything is installed. They are skipped when bash is not installed.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tools.release_run import nodeids

ROOT = Path(__file__).resolve().parents[3]
FOLDER = ROOT / 'tools' / 'release_run'
LIB = FOLDER / 'lib.sh'
CPU_FULL = FOLDER / 'cpu_full.sh'
CHIP_DAY = FOLDER / 'chip_day.sh'

CPU_STEPS = [
    'preflight', 'static-package', 'static-manifest', 'static-imports', 'marker-audit', 'install', 'toolchain',
    'quickstart', 'cpu', 'examples', 'simulator', 'triage-cpu', 'triage-examples', 'triage-simulator', 'confirm',
]
CHIP_STEPS = [
    'preflight', 'install', 'static', 'first-g2', 'simulator', 'triage-simulator', 'chip', 'triage-chip',
    'bench-default', 'bench-fused', 'bench-g2', 'bench-exit', 'bench-balance', 'bench-dense', 'bench-matrix',
    'pathtrace-timing', 'pathtrace-images', 'baseline', 'bench-table', 'confirm',
]
# The steps that end the run when they fail.
CPU_STOP = {'preflight', 'install', 'toolchain'}
CHIP_STOP = {'preflight', 'install', 'first-g2'}

STEP_CALL = re.compile(r'^\s*rr_(step|skip)\s+([A-Za-z0-9._-]+)(?:\s+(\S+))?', re.MULTILINE)
OPTION = re.compile(r'(?<![\w-])--[a-z][a-z0-9-]*')


@pytest.fixture
def bash():
    """The bash executable; the test is skipped when there is none."""
    path = shutil.which('bash')
    if path is None:
        pytest.skip('bash is not installed')
    return path


def _text(path):
    """The script with comment lines removed and continuation lines joined."""
    lines = [line for line in path.read_text(encoding='utf-8').splitlines() if not line.lstrip().startswith('#')]
    return '\n'.join(lines).replace('\\\n', ' ')


def _steps(path):
    """(name, kind, policy) of every rr_step / rr_skip call, in order; policy is None for rr_skip."""
    return [(match[2], match[1], match[3] if match[1] == 'step' else None) for match in STEP_CALL.finditer(_text(path))]


def _order(path):
    """The step names in order of first appearance."""
    names = []
    for name, _, _ in _steps(path):
        if name not in names:
            names.append(name)
    return names


def _function(text, name):
    """The body of the shell function ``name() { ... }`` (up to the closing brace in column 0)."""
    match = re.search(rf'^{re.escape(name)}\(\) \{{\n(.*?)^\}}', text, re.MULTILINE | re.DOTALL)
    assert match is not None, f'function {name} not found'
    return match[1]


def _lines(text, prefix):
    """Every line of ``text`` that starts with ``prefix`` after leading blanks."""
    return [line for line in text.splitlines() if line.lstrip().startswith(prefix)]


def _assignment(text, name):
    """The lines that assign the shell variable ``name`` (``NAME=...`` anywhere on the line)."""
    pattern = re.compile(rf'(?<![\w$]){re.escape(name)}=')
    return [line for line in text.splitlines() if pattern.search(line)]


def _options(*chunks):
    return set(OPTION.findall('\n'.join(chunks)))


def _declared(parser):
    return {option for action in parser._actions for option in action.option_strings}


# --- syntax ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('path', [LIB, CPU_FULL, CHIP_DAY], ids=lambda path: path.name)
def test_bash_syntax(bash, path):
    result = subprocess.run([bash, '-n', str(path)], capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('path', [CPU_FULL, CHIP_DAY], ids=lambda path: path.name)
def test_script_shape(path):
    text = path.read_text(encoding='utf-8')
    assert text.startswith('#!/usr/bin/env bash\n')
    assert 'set -uo pipefail' in text
    assert not re.search(r'^\s*set -e', text, re.MULTILINE)
    assert re.search(r'^\. "\$\(cd "\$\(dirname "\$\{BASH_SOURCE\[0\]\}"\)" && pwd -P\)/lib\.sh"$', text, re.MULTILINE)
    assert text.rstrip().endswith('rr_finish\nexit "$RR_STATUS"')
    assert all(len(line) <= 120 for line in text.splitlines())


# --- step order and policies -----------------------------------------------------------------------------------

def test_cpu_full_step_order():
    assert _order(CPU_FULL) == CPU_STEPS


def test_chip_day_step_order():
    assert _order(CHIP_DAY) == CHIP_STEPS


@pytest.mark.parametrize(('path', 'stop'), [(CPU_FULL, CPU_STOP), (CHIP_DAY, CHIP_STOP)],
                         ids=['cpu_full.sh', 'chip_day.sh'])
def test_step_policies(path, stop):
    for name, kind, policy in _steps(path):
        if kind == 'step':
            assert policy == ('stop' if name in stop else 'continue'), name


def test_cpu_full_skips_steps_without_their_input():
    """The simulator step needs --with-simulator; each triage step skips when its JUnit file is missing."""
    calls = {}
    for name, kind, _ in _steps(CPU_FULL):
        calls.setdefault(name, set()).add(kind)
    for name in ('simulator', 'triage-cpu', 'triage-examples', 'triage-simulator'):
        assert calls[name] == {'step', 'skip'}, name
    text = _text(CPU_FULL)
    for tier in ('cpu', 'examples', 'simulator'):
        assert f'[[ -f $RR_RESULTS/junit/{tier}.xml ]]' in text


def test_chip_day_skips_triage_without_junit():
    calls = {}
    for name, kind, _ in _steps(CHIP_DAY):
        calls.setdefault(name, set()).add(kind)
    assert calls['triage-simulator'] == {'step', 'skip'}
    assert calls['triage-chip'] == {'step', 'skip'}


# --- pytest options --------------------------------------------------------------------------------------------

def test_pytest_options():
    for path in (CPU_FULL, CHIP_DAY):
        text = _text(path)
        assert 'PYTEST_COMMON=(-ra --tb=short -p no:cacheprovider -o junit_family=xunit1)' in text
        assert '"pytest-xdist>=3.5"' in text and '"pytest-timeout>=2.3"' in text
    cpu = _text(CPU_FULL)
    assert "CPU_MARKERS='not simulator and not compiled and not chip'" in cpu
    assert "SIM_MARKERS='(simulator or compiled) and not chip'" in cpu
    assert 'python -m pytest -m "$CPU_MARKERS" --ignore=tests/examples' in _function(cpu, 'cpu_tier')
    assert 'python -m pytest tests/examples -m "$CPU_MARKERS"' in _function(cpu, 'examples_tier')
    assert 'python -m pytest tests -m "$SIM_MARKERS"' in _function(cpu, 'simulator_tier')
    for name, timeout in (('cpu_tier', 'TEST_TIMEOUT'), ('examples_tier', 'TEST_TIMEOUT'),
                          ('simulator_tier', 'SIM_TIMEOUT')):
        body = _function(cpu, name)
        assert '-n "$JOBS"' in body and f'--timeout "${timeout}"' in body, name
    chip = _text(CHIP_DAY)
    first = _function(chip, 'first_g2')
    assert 'python -m pytest --chip "$G2_NODE"' in first
    assert '--require-pass' in first and '-n ' not in first
    suite = _function(chip, 'chip_tier')
    assert 'python -m tools.release_run.chip_suite --journals "$RR_RESULTS/chip/journals" --' in suite
    assert '--timeout-method=thread' in suite and '-n ' not in suite


def test_quickstart_runs_from_the_results_folder():
    body = _function(_text(CPU_FULL), 'quickstart')
    assert 'cd "$RR_RESULTS"' in body
    assert 'python "$RR_ROOT/examples/quick_start.py" --device cpu' in body


def test_quickstart_notes_when_it_does_not_count_for_the_gate():
    body = _function(_text(CPU_FULL), 'quickstart')
    assert 'if ((WITH_SIMULATOR)); then' in body and 'elif ((EDITABLE)); then' in body
    assert body.count('rr_note "') == 2
    assert body.index('rr_note') < body.index('examples/quick_start.py')


@pytest.mark.parametrize('path', [CPU_FULL, CHIP_DAY], ids=lambda path: path.name)
def test_tools_never_run_with_the_system_python3(path):
    """The tools need Python 3.11 or newer: before the install $PYTHON runs them, after it rr_python."""
    text = _text(path)
    assert not re.search(r'(?<![\w-])python3 -B', text)
    for tool in ('triage.py', 'confirm.py'):
        assert f'"$(rr_python)" -B tools/release_run/{tool}' in text, tool


def test_cpu_full_checks_before_the_install_use_the_checked_python():
    text = _text(CPU_FULL)
    install = text.index('rr_step install ')
    for name in ('static-package', 'static-manifest', 'static-imports', 'marker-audit'):
        line = _lines(text, f'rr_step {name} ')[0]
        assert text.index(line) < install, name
        assert 'run "$PYTHON" -B tools/' in line, name


def test_bench_run_notes_the_report():
    body = _function(_text(CHIP_DAY), 'bench_run')
    assert '[[ $previous == --output ]] && output=$argument' in body
    assert 'rr_note "wrote ${output#"$RR_RESULTS"/}"' in body
    assert body.rstrip().endswith('return "$status"')


# --- the first G=2 test ----------------------------------------------------------------------------------------

def test_g2_default_resolves():
    match = re.search(r"^G2_DEFAULT='([^']+)'$", CHIP_DAY.read_text(encoding='utf-8'), re.MULTILINE)
    assert match is not None
    node = match[1]
    assert node.startswith('tests/chip/') and node.endswith('-2]')
    resolution = nodeids.resolve(ROOT, node)
    assert resolution.ok, resolution.problem
    assert resolution.param_checked, nodeids.explain(ROOT, node)
    assert 'G2_NODE=${G2_NODE:-$G2_DEFAULT}' in CHIP_DAY.read_text(encoding='utf-8')


# --- options of the tools chip_day.sh calls --------------------------------------------------------------------

def test_bench_options_exist():
    from tools.bench import bench

    text = _text(CHIP_DAY)
    assert text.count('python -m tools.bench.bench ') == 1
    used = _options(_function(text, 'bench_run'), *_lines(text, 'rr_step bench-'),
                    *_assignment(text, 'BENCH_TIMING'), *_assignment(text, 'BENCH_PRICE'))
    expected = {'--device', '--cores', '--nenv', '--warmup-s', '--record-s', '--check-steps', '--price-per-hour',
                '--fused', '--envs-per-partition', '--convergence-exit', '--balance-engines', '--dense-inertia',
                '--matrix-engine-hessian', '--scenes', '--output'}
    assert expected <= used
    missing = used - _declared(bench.build_parser())
    assert not missing, f'chip_day.sh passes options tools.bench.bench does not declare: {sorted(missing)}'


def test_bench_steps():
    """Each speed step adds exactly its own setting to the fused step."""
    text = _text(CHIP_DAY)
    steps = {line.split()[1]: line for line in _lines(text, 'rr_step bench-') if 'bench_run' in line}
    settings = {'--fused', '--envs-per-partition', '--convergence-exit', '--balance-engines', '--dense-inertia',
                '--matrix-engine-hessian'}
    expected = {
        'bench-default': set(),
        'bench-fused': {'--fused'},
        'bench-g2': {'--fused', '--envs-per-partition'},
        'bench-exit': {'--fused', '--convergence-exit'},
        'bench-balance': {'--fused', '--balance-engines'},
        'bench-dense': {'--fused', '--dense-inertia'},
        'bench-matrix': {'--fused', '--matrix-engine-hessian'},
    }
    assert set(steps) == set(expected)
    for name, wanted in expected.items():
        assert _options(steps[name]) & settings == wanted, name
    assert '--nenv 128,1024' in steps['bench-default']
    assert '--envs-per-partition 2' in steps['bench-g2']
    assert '--scenes humanoid_fall,boxstack' in steps['bench-exit']
    for name in ('bench-dense', 'bench-matrix'):
        assert '--scenes "$ISLANDS_OFF"' in steps[name], name
    assert 'ISLANDS_OFF=humanoid_training,humanoid_fall,boxstack' in text


def test_baseline_options_exist():
    from tools.bench import mujoco_baseline

    text = _text(CHIP_DAY)
    body = _function(text, 'baseline_run')
    assert 'rr_wait_idle "$IDLE_MAX_S" "$IDLE_LOAD"' in body
    assert body.index('rr_wait_idle') < body.index('python -m tools.bench.mujoco_baseline')
    assert text.count('python -m tools.bench.mujoco_baseline ') == 1
    used = _options(body, *_assignment(text, 'BENCH_TIMING'), *_assignment(text, 'BENCH_PRICE'))
    assert '--check-steps' not in used
    assert {'--nenv', '--warmup-s', '--record-s', '--output'} <= used
    missing = used - _declared(mujoco_baseline.build_parser())
    assert not missing, f'chip_day.sh passes options mujoco_baseline does not declare: {sorted(missing)}'


def test_pathtrace_options_exist():
    from tools.release_run import pathtrace_timing

    text = _text(CHIP_DAY)
    body = _function(text, 'pathtrace_timing_runs')
    assert body.count('python -m tools.release_run.pathtrace_timing ') == 2
    assert text.count('python -m tools.release_run.pathtrace_timing ') == 2
    used = _options(body)
    assert {'--device', '--resident', '--spp', '--nenv', '--images', '--output'} <= used
    missing = used - _declared(pathtrace_timing.build_parser())
    assert not missing, f'chip_day.sh passes options pathtrace_timing does not declare: {sorted(missing)}'


def test_bench_table_gets_every_bench_report():
    text = _text(CHIP_DAY)
    written = set(re.findall(r'\$RR_RESULTS/bench/([\w-]+\.json)', text)) - {'table.json'}
    body = _function(text, 'bench_table')
    passed = set(re.findall(r'\$bench/([\w-]+\.json)', body)) - {'table.json'}
    assert written == passed
    assert '--baseline "$bench/cpu.json"' in body


# --- --help and bad options ------------------------------------------------------------------------------------

def _run(bash, tmp_path, script, *args):
    env = dict(os.environ, HOME=str(tmp_path))
    return subprocess.run([bash, str(script), *args], capture_output=True, text=True, env=env, cwd=tmp_path,
                          timeout=60, check=False)


@pytest.mark.parametrize('path', [CPU_FULL, CHIP_DAY], ids=lambda path: path.name)
def test_help_exits_zero(bash, tmp_path, path):
    result = _run(bash, tmp_path, path, '--help')
    assert result.returncode == 0, result.stderr
    assert 'Usage:' in result.stdout
    assert f'bash tools/release_run/{path.name}' in result.stdout
    for name in _order(path):
        assert name in result.stdout, name
    assert not (tmp_path / 'neuron_sim-release-runs').exists()


@pytest.mark.parametrize('path', [CPU_FULL, CHIP_DAY], ids=lambda path: path.name)
def test_unknown_option_exits_two(bash, tmp_path, path):
    result = _run(bash, tmp_path, path, '--no-such-option')
    assert result.returncode == 2
    assert '--no-such-option' in result.stderr
    assert not (tmp_path / 'neuron_sim-release-runs').exists()
