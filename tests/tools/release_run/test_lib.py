"""tools/release_run/lib.sh: results folder, steps.tsv rows, step selection, stop policy and notes.

Each test writes a small Bash script into tmp_path that sources the library and runs a few steps made of shell
functions, then reads the results folder. HOME is set to tmp_path, so the default results folder lands there too.
The tests are skipped when bash is not installed.
"""

import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
LIB = ROOT / 'tools' / 'release_run' / 'lib.sh'
HEADER = ['index', 'name', 'policy', 'status', 'exit', 'start_utc', 'seconds', 'log', 'note']

# Step functions shared by every script. `bad` fails with exit status 3.
FUNCTIONS = """
ok() { echo "hello from ok"; }
bad() { echo "broken on purpose" >&2; return 3; }
"""

# The usual steps: a passing step, a failing continue step, a third step and a skipped one.
STEPS = """
rr_step first continue ok
rr_step second continue bad
rr_step third continue ok
rr_skip fourth "not wanted here"
"""


@pytest.fixture
def bash():
    """The bash executable; the test is skipped when there is none."""
    path = shutil.which('bash')
    if path is None:
        pytest.skip('bash is not installed')
    return path


def _run(bash, tmp_path, body, *args, before_init='', stdin_text=''):
    """Write a script that sources lib.sh and runs ``body`` between rr_init and rr_finish, then run it."""
    script = tmp_path / 'script.sh'
    script.write_text('\n'.join([
        'set -uo pipefail',
        f'. "{LIB}"',
        FUNCTIONS,
        'rr_parse_common "$@"',
        before_init,
        'rr_init test',
        body,
        'rr_finish',
        'exit "$RR_STATUS"',
        '',
    ]), encoding='utf-8')
    env = dict(os.environ, HOME=str(tmp_path), PYTHON=sys.executable)
    return subprocess.run([bash, str(script), *args], input=stdin_text, capture_output=True, text=True, env=env,
                          timeout=300, check=False)


def _rows(results):
    """The rows of steps.tsv as dicts; the header row is checked."""
    lines = (results / 'steps.tsv').read_text(encoding='utf-8').splitlines()
    assert lines[0].split('\t') == HEADER
    rows = []
    for line in lines[1:]:
        cells = line.split('\t')
        assert len(cells) == len(HEADER), line
        rows.append(dict(zip(HEADER, cells, strict=True)))
    return rows


def _env(results):
    facts = {}
    for line in (results / 'run.env').read_text(encoding='utf-8').splitlines():
        key, _, value = line.partition('=')
        facts[key] = value
    return facts


def test_steps_rows_and_summary(bash, tmp_path):
    results = tmp_path / 'R'
    done = _run(bash, tmp_path, STEPS, '--results', str(results), '--skip', 'third')
    assert done.returncode == 1, done.stderr                     # step "second" failed
    rows = _rows(results)
    assert [row['index'] for row in rows] == ['01', '02', '03', '04']
    assert [row['name'] for row in rows] == ['first', 'second', 'third', 'fourth']
    assert [row['status'] for row in rows] == ['passed', 'failed', 'skipped', 'skipped']

    first, second, third, fourth = rows
    assert (first['policy'], first['exit'], first['log']) == ('continue', '0', 'logs/01-first.log')
    assert re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ', first['start_utc'])
    assert first['seconds'].isdigit()
    assert 'hello from ok' in (results / first['log']).read_text(encoding='utf-8')
    assert (second['exit'], second['log']) == ('3', 'logs/02-second.log')
    assert 'broken on purpose' in (results / second['log']).read_text(encoding='utf-8')   # stderr is logged too
    assert third['note'] == 'not selected'
    assert not (results / 'logs' / '03-third.log').exists()
    assert fourth['note'] == 'not wanted here'

    assert 'hello from ok' in done.stdout                                   # the console sees the output too
    assert (results / 'junit').is_dir()
    assert (results / 'summary.md').is_file()
    assert (results / 'summary.json').is_file()
    env = _env(results)
    assert env['kind'] == 'test'
    assert env['root'] == str(ROOT.resolve())
    assert env['dirty'] in ('0', '1', 'unknown')
    assert env['python'] == platform.python_version()
    assert {'commit', 'started_utc', 'host', 'finished_utc'} <= env.keys()


def test_every_step_passing_gives_status_zero(bash, tmp_path):
    results = tmp_path / 'R'
    done = _run(bash, tmp_path, 'rr_step one stop ok\nrr_step two continue ok', '--results', str(results))
    assert done.returncode == 0, done.stderr
    assert [row['status'] for row in _rows(results)] == ['passed', 'passed']
    assert 'every step that ran passed' in done.stdout


def test_default_results_folder_is_under_home(bash, tmp_path):
    done = _run(bash, tmp_path, 'rr_step one continue ok')
    assert done.returncode == 0, done.stderr
    runs = list((tmp_path / 'neuron_sim-release-runs').iterdir())
    assert len(runs) == 1
    assert re.fullmatch(r'\d{8}T\d{6}Z-test', runs[0].name)
    assert f'results: {runs[0].resolve()}' in done.stdout
    assert _rows(runs[0])[0]['status'] == 'passed'


def test_from_selects_the_named_step_and_every_later_one(bash, tmp_path):
    results = tmp_path / 'R'
    done = _run(bash, tmp_path, STEPS, '--results', str(results), '--from', 'third')
    assert done.returncode == 0, done.stderr                     # the failing step did not run
    rows = _rows(results)
    assert [row['status'] for row in rows] == ['skipped', 'skipped', 'passed', 'skipped']
    assert rows[0]['note'] == rows[1]['note'] == 'not selected'
    assert rows[2]['log'] == 'logs/03-third.log'                 # numbering does not depend on the selection


def test_from_can_name_a_skipped_step(bash, tmp_path):
    results = tmp_path / 'R'
    body = 'rr_step first continue ok\nrr_skip middle "off today"\nrr_step last continue ok'
    done = _run(bash, tmp_path, body, '--results', str(results), '--from', 'middle')
    assert done.returncode == 0, done.stderr
    assert [row['status'] for row in _rows(results)] == ['skipped', 'skipped', 'passed']


def test_from_naming_no_step_fails(bash, tmp_path):
    results = tmp_path / 'R'
    done = _run(bash, tmp_path, STEPS, '--results', str(results), '--from', 'nowhere')
    assert done.returncode == 1
    assert 'matched no step' in done.stderr
    assert {row['status'] for row in _rows(results)} == {'skipped'}


def test_only_runs_the_listed_steps(bash, tmp_path):
    results = tmp_path / 'R'
    done = _run(bash, tmp_path, STEPS, '--results', str(results), '--only', 'first,third')
    assert done.returncode == 0, done.stderr
    assert [row['status'] for row in _rows(results)] == ['passed', 'skipped', 'passed', 'skipped']


def test_failing_stop_step_ends_the_run(bash, tmp_path):
    results = tmp_path / 'R'
    body = 'rr_step first continue ok\nrr_step halt stop bad\nrr_step after continue ok\necho "never here"'
    done = _run(bash, tmp_path, body, '--results', str(results))
    assert done.returncode == 1
    assert 'stopped: step halt failed (exit 3)' in done.stderr
    assert 'never here' not in done.stdout
    rows = _rows(results)
    assert [(row['name'], row['status']) for row in rows] == [('first', 'passed'), ('halt', 'failed')]
    assert 'finished_utc' in _env(results)
    assert 'The run stopped at step halt.' in (results / 'summary.md').read_text(encoding='utf-8')


def test_failing_continue_step_returns_its_status(bash, tmp_path):
    results = tmp_path / 'R'
    done = _run(bash, tmp_path, 'rr_step second continue bad; echo "status=$?"', '--results', str(results))
    assert 'status=3' in done.stdout
    assert done.returncode == 1


def test_steps_run_from_the_repository_root(bash, tmp_path):
    results = tmp_path / 'R'
    body = 'where() { pwd -P; }\nrr_step where continue where'
    done = _run(bash, tmp_path, body, '--results', str(results))
    assert done.returncode == 0, done.stderr
    assert str(ROOT.resolve()) in (results / 'logs' / '01-where.log').read_text(encoding='utf-8')


def test_steps_read_no_input(bash, tmp_path):
    results = tmp_path / 'R'
    body = 'reader() { if read -r line; then echo "read: $line"; else echo "no input"; fi; }\n' \
           'rr_step reader continue reader'
    done = _run(bash, tmp_path, body, '--results', str(results), stdin_text='typed text\n')
    assert done.returncode == 0, done.stderr
    log = (results / 'logs' / '01-reader.log').read_text(encoding='utf-8')
    assert 'no input' in log
    assert 'typed text' not in log


def test_notes_inside_and_after_a_step(bash, tmp_path):
    results = tmp_path / 'R'
    body = '\n'.join([
        'inner() { rr_note "wrote bench/fused.json"; rr_note "second note"; }',
        'rr_step inner continue inner',
        'rr_note "after the step"',
        'rr_skip later "not today"',
        'rr_note "extra"',
    ])
    done = _run(bash, tmp_path, body, '--results', str(results))
    assert done.returncode == 0, done.stderr
    inner, later = _rows(results)
    assert inner['note'] == 'wrote bench/fused.json; second note; after the step'
    assert later['note'] == 'not today; extra'
    assert not list(results.glob('.notes-*'))


def test_notes_lose_tabs_and_newlines(bash, tmp_path):
    results = tmp_path / 'R'
    body = 'rr_step one continue ok\nrr_note "$(printf \'a\\tb\\nc\')"'
    done = _run(bash, tmp_path, body, '--results', str(results))
    assert done.returncode == 0, done.stderr
    assert _rows(results)[0]['note'] == 'a b c'


def test_rr_python_prefers_the_virtual_environment(bash, tmp_path):
    results = tmp_path / 'R'
    venv = tmp_path / 'venv'
    (venv / 'bin').mkdir(parents=True)
    fake = venv / 'bin' / 'python'
    fake.write_text('#!/bin/sh\nexit 0\n', encoding='utf-8')
    fake.chmod(0o755)
    body = '\n'.join([
        'unset VIRTUAL_ENV',
        'rr_python >"$RR_RESULTS/without.txt"',
        f'export VIRTUAL_ENV="{venv}"',
        'rr_python >"$RR_RESULTS/with.txt"',
        'unset VIRTUAL_ENV',
    ])
    done = _run(bash, tmp_path, body, '--results', str(results))
    assert done.returncode == 0, done.stderr
    assert (results / 'without.txt').read_text(encoding='utf-8').strip() == shutil.which(sys.executable)
    assert (results / 'with.txt').read_text(encoding='utf-8').strip() == str(fake)
    # The summary is written by rr_python, here the Python that runs the tests.
    assert (results / 'summary.md').is_file()


def test_non_empty_results_folder_is_refused(bash, tmp_path):
    results = tmp_path / 'R'
    results.mkdir()
    (results / 'old.txt').write_text('from an earlier run', encoding='utf-8')
    done = _run(bash, tmp_path, 'rr_step one continue ok', '--results', str(results))
    assert done.returncode == 2
    assert 'not empty' in done.stderr
    assert sorted(path.name for path in results.iterdir()) == ['old.txt']


def test_empty_results_folder_is_accepted(bash, tmp_path):
    results = tmp_path / 'R'
    results.mkdir()
    done = _run(bash, tmp_path, 'rr_step one continue ok', f'--results={results}')
    assert done.returncode == 0, done.stderr
    assert _rows(results)[0]['status'] == 'passed'


def test_bad_policy_is_refused(bash, tmp_path):
    results = tmp_path / 'R'
    done = _run(bash, tmp_path, 'rr_step one maybe ok', '--results', str(results))
    assert done.returncode == 2
    assert 'policy must be stop or continue' in done.stderr


def test_parse_common_keeps_unknown_arguments(bash, tmp_path):
    show = '\n'.join([
        'printf "arg=<%s>\\n" "${RR_ARGS[@]}"',
        'echo "only=$RR_ONLY skip=$RR_SKIP from=$RR_FROM python=$PYTHON jobs=$JOBS help=$RR_HELP"',
        'echo "results=$RR_RESULTS"',
        'exit 0',
    ])
    done = _run(bash, tmp_path, '', '--quick', '--only', 'a, b', '--skip=c', '--from', 'd', '--python', 'py3',
                '--jobs', '4', '--results', 'somewhere', '-h', '--with-simulator', '--', '--only', 'x',
                before_init=show)
    assert done.returncode == 0, done.stderr
    args = re.findall(r'arg=<(.*)>', done.stdout)
    assert args == ['--quick', '--with-simulator', '--', '--only', 'x']
    assert 'only=a,b skip=c from=d python=py3 jobs=4 help=1' in done.stdout
    assert 'results=somewhere' in done.stdout
    assert not (tmp_path / 'somewhere').exists()                 # nothing is created before rr_init


def test_option_without_value_is_refused(bash, tmp_path):
    done = _run(bash, tmp_path, 'rr_step one continue ok', '--only')
    assert done.returncode == 2
    assert '--only needs a value' in done.stderr


def test_wait_idle_records_the_load(bash, tmp_path):
    results = tmp_path / 'R'
    done = _run(bash, tmp_path, 'rr_wait_idle 0 100000', '--results', str(results))
    assert done.returncode == 0, done.stderr
    load = _env(results)['load_before_baseline']
    assert load == 'unknown' or re.fullmatch(r'\d+(\.\d+)?', load)
