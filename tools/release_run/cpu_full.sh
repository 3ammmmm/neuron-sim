#!/usr/bin/env bash
# The first CPU run of neuron_sim in one command: a fresh virtual environment, the static checks, the whole cpu
# test tier, every example, the quick start, a triage report per tier and the status of every item a run must
# confirm. Everything goes into one results folder with a summary.md that is rewritten after every step.
#
# Usage:
#   bash tools/release_run/cpu_full.sh [--results DIR] [--python PY] [--jobs N] [--editable] [--with-simulator]
#                                      [--only a,b] [--skip a,b] [--from NAME]
#
# Options:
#   --results DIR      results folder; must be new or empty
#                      (default: $HOME/neuron_sim-release-runs/<UTC stamp>-cpu)
#   --python PY        Python 3.12 or newer that creates the virtual environment (default: python3.12)
#   --jobs N           pytest-xdist workers for the test steps (default: auto)
#   --editable         install the package with pip install -e (default: a normal install)
#   --with-simulator   also install the NKI simulator and the compiler from the Neuron package index and run the
#                      simulator tier (a CPU machine is enough)
#   --only a,b         run only these steps
#   --skip a,b         leave these steps out
#   --from NAME        start at step NAME; every later step runs too
#   -h, --help         print this text and exit
#
# Environment:
#   TEST_TIMEOUT   seconds one test of the cpu and examples steps may take (default 900)
#   SIM_TIMEOUT    seconds one test of the simulator step may take (default 3600)
#   NEURON_PINS    exact toolchain pins added to the install line with --with-simulator,
#                  for example "nki==X neuronx-cc==Y"
#   NEURON_SIM_COMMIT  commit recorded in run.env when the tree has no .git (a `git archive` copy)
#
# Steps, in order (stop: a failure ends the run; continue: the run goes on):
#   preflight         stop      Python 3.12+ is there; prints the commit and whether the tree is dirty (unknown
#                               without .git, as in a `git archive` copy)
#   static-package    continue  $PYTHON -B tools/check_package.py --strict
#   static-manifest   continue  $PYTHON -B tools/build_manifest.py --check
#   static-imports    continue  $PYTHON -B tools/check_imports_static.py --collection
#   marker-audit      continue  $PYTHON -B tools/release_run/marker_audit.py --strict: every test that needs the
#                               toolchain carries its marker
#   install           stop      fresh venv in the results folder, pip install ".[test,mesh]" and the pytest plugins
#   toolchain         stop      toolchain.json; the reference device (and the simulator) must be ready
#   quickstart        continue  examples/quick_start.py on the cpu device, started from the results folder; it
#                               counts for release gate item 6 only without --editable and --with-simulator,
#                               and its row in steps.tsv says so otherwise
#   cpu               continue  the cpu test tier, junit/cpu.xml
#   examples          continue  tests/examples on the cpu device, junit/examples.xml
#   simulator         continue  only with --with-simulator: the simulator tier, junit/simulator.xml
#   triage-cpu, triage-examples, triage-simulator
#                     continue  triage-<tier>.md, .json and failed-<tier>.txt (skipped without the JUnit file)
#   confirm           continue  confirm-status.md and .json
#
# Resume: a results folder is never reused, so a resumed run writes a new one. When the run resumes after the
# install step, activate the virtual environment of the earlier run first:
#   . <earlier results>/venv/bin/activate
#   bash tools/release_run/cpu_full.sh --from cpu
# The triage-* and confirm steps read only the new folder, so --from triage-cpu or --from confirm cannot redo
# them for an earlier run. Run the tools on the earlier folder instead (docs/chip-day.md, "How to resume"):
#   python3 -B tools/release_run/triage.py R/junit/cpu.xml --output R/triage-cpu.md
#   python3 -B tools/release_run/confirm.py status --junit R/junit --output R/confirm-status.md
#
# Exit status: 0 when every step that ran passed, 1 when a step failed, 2 for a bad option.
# The runbook is docs/chip-day.md.

set -uo pipefail

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)/lib.sh"

NEURON_INDEX=https://pip.repos.neuron.amazonaws.com
PLUGINS=("pytest-xdist>=3.5" "pytest-timeout>=2.3")
# Options of every pytest run: short tracebacks and xunit1 JUnit files are what triage.py reads best.
PYTEST_COMMON=(-ra --tb=short -p no:cacheprovider -o junit_family=xunit1)
CPU_MARKERS='not simulator and not compiled and not chip'
SIM_MARKERS='(simulator or compiled) and not chip'

usage() {
    awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "${BASH_SOURCE[0]}"
}

# Print a command on standard error (it lands in the step log), then run it.
run() {
    {
        printf '+'
        printf ' %q' "$@"
        printf '\n'
    } >&2
    "$@"
}

# --- options ---------------------------------------------------------------------------------------------------

EDITABLE=0
WITH_SIMULATOR=0
rr_parse_common "$@"
if ((RR_HELP)); then
    usage
    exit 0
fi
for argument in ${RR_ARGS[@]+"${RR_ARGS[@]}"}; do
    case $argument in
        --editable) EDITABLE=1 ;;
        --with-simulator) WITH_SIMULATOR=1 ;;
        *)
            echo "error: unknown option '$argument' (see bash tools/release_run/cpu_full.sh --help)" >&2
            exit 2
            ;;
    esac
done

TEST_TIMEOUT=${TEST_TIMEOUT:-900}
SIM_TIMEOUT=${SIM_TIMEOUT:-3600}
NEURON_PINS=${NEURON_PINS:-}
read -r -a PINS <<<"$NEURON_PINS"

# --- steps -----------------------------------------------------------------------------------------------------

preflight() {
    local status=0
    if ! command -v "$PYTHON" >/dev/null 2>&1; then
        echo "error: Python '$PYTHON' not found; pass --python with a Python 3.12 or newer"
        status=1
    elif ! "$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)'; then
        echo "error: $PYTHON is $("$PYTHON" -c 'import platform; print(platform.python_version())'); 3.12 or newer"
        status=1
    else
        echo "python: $(command -v "$PYTHON") $("$PYTHON" -c 'import platform; print(platform.python_version())')"
    fi
    # rr_init read both; a tree without .git (a `git archive` copy) or a host without git gives unknown.
    echo "commit: $RR_COMMIT"
    case $RR_DIRTY in
        1) echo "tree: dirty (uncommitted changes)" ;;
        0) echo "tree: clean" ;;
        *) echo "tree: unknown (not a git checkout, or git not found; set NEURON_SIM_COMMIT to record the commit)" ;;
    esac
    echo "results: $RR_RESULTS"
    echo "jobs: $JOBS; test timeout: ${TEST_TIMEOUT} s; simulator timeout: ${SIM_TIMEOUT} s"
    echo "editable: $EDITABLE; with simulator: $WITH_SIMULATOR; pins: ${NEURON_PINS:-none}"
    return "$status"
}

install_packages() {
    rr_venv "$RR_RESULTS/venv" || return 1
    local pip_line=(python -m pip install)
    ((EDITABLE)) && pip_line+=(-e)
    if ((WITH_SIMULATOR)); then
        pip_line+=("$RR_ROOT[test,mesh,simulator]" "neuronx-cc>=2.29" "${PLUGINS[@]}" ${PINS[@]+"${PINS[@]}"})
        pip_line+=(--extra-index-url "$NEURON_INDEX")
    else
        pip_line+=("$RR_ROOT[test,mesh]" "${PLUGINS[@]}")
    fi
    run "${pip_line[@]}" || return 1
    python -m pip freeze >"$RR_RESULTS/pip-freeze.txt" || return 1
    echo "wrote $RR_RESULTS/pip-freeze.txt"
}

toolchain() {
    local status=0
    run python -m neuron_sim.ops.toolchain --json >"$RR_RESULTS/toolchain.json" || status=1
    echo "wrote $RR_RESULTS/toolchain.json"
    run python -m neuron_sim.ops.toolchain --require reference || status=1
    if ((WITH_SIMULATOR)); then
        run python -m neuron_sim.ops.toolchain --require simulator || status=1
    fi
    return "$status"
}

# From inside the results folder, so that the installed package is the one that runs.
quickstart() {
    if ((WITH_SIMULATOR)); then
        rr_note "the toolchain is installed here: does not count for release gate item 6"
    elif ((EDITABLE)); then
        rr_note "editable install: does not count for release gate item 6"
    fi
    cd "$RR_RESULTS" || return 1
    run python "$RR_ROOT/examples/quick_start.py" --device cpu --nenv 4 --steps 50 --out "$RR_RESULTS/quickstart"
}

cpu_tier() {
    run python -m pytest -m "$CPU_MARKERS" --ignore=tests/examples "${PYTEST_COMMON[@]}" \
        --junitxml="$RR_RESULTS/junit/cpu.xml" -n "$JOBS" --timeout "$TEST_TIMEOUT"
}

examples_tier() {
    run python -m pytest tests/examples -m "$CPU_MARKERS" "${PYTEST_COMMON[@]}" \
        --junitxml="$RR_RESULTS/junit/examples.xml" -n "$JOBS" --timeout "$TEST_TIMEOUT"
}

simulator_tier() {
    run python -m pytest tests -m "$SIM_MARKERS" "${PYTEST_COMMON[@]}" \
        --junitxml="$RR_RESULTS/junit/simulator.xml" -n "$JOBS" --timeout "$SIM_TIMEOUT"
}

# Triage of one tier: $1 is cpu, examples or simulator.
triage() {
    run "$(rr_python)" -B tools/release_run/triage.py "$RR_RESULTS/junit/$1.xml" --title "$1 tier" \
        --output "$RR_RESULTS/triage-$1.md" --json "$RR_RESULTS/triage-$1.json" \
        --failed-list "$RR_RESULTS/failed-$1.txt"
}

# --- the run ---------------------------------------------------------------------------------------------------

rr_init cpu

rr_step preflight stop preflight
# Before the install there is no virtual environment: run the checks with $PYTHON, which preflight checked.
rr_step static-package continue run "$PYTHON" -B tools/check_package.py --strict
rr_step static-manifest continue run "$PYTHON" -B tools/build_manifest.py --check
rr_step static-imports continue run "$PYTHON" -B tools/check_imports_static.py --collection
rr_step marker-audit continue run "$PYTHON" -B tools/release_run/marker_audit.py --strict \
    --json "$RR_RESULTS/marker-audit.json"
rr_step install stop install_packages
rr_step toolchain stop toolchain
rr_step quickstart continue quickstart
rr_step cpu continue cpu_tier
rr_step examples continue examples_tier
if ((WITH_SIMULATOR)); then
    rr_step simulator continue simulator_tier
else
    rr_skip simulator "pass --with-simulator to run the simulator tier"
fi
if [[ -f $RR_RESULTS/junit/cpu.xml ]]; then
    rr_step triage-cpu continue triage cpu
else
    rr_skip triage-cpu "no junit/cpu.xml in this results folder"
fi
if [[ -f $RR_RESULTS/junit/examples.xml ]]; then
    rr_step triage-examples continue triage examples
else
    rr_skip triage-examples "no junit/examples.xml in this results folder"
fi
if [[ -f $RR_RESULTS/junit/simulator.xml ]]; then
    rr_step triage-simulator continue triage simulator
else
    rr_skip triage-simulator "no junit/simulator.xml in this results folder"
fi
rr_step confirm continue run "$(rr_python)" -B tools/release_run/confirm.py status --junit "$RR_RESULTS/junit" \
    --output "$RR_RESULTS/confirm-status.md" --json "$RR_RESULTS/confirm-status.json"

rr_finish
exit "$RR_STATUS"
