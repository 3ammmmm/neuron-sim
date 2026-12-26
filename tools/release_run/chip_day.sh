#!/usr/bin/env bash
# The chip day of neuron_sim in one command. In this order: install the Neuron toolchain, run one G=2 packed
# kernel-contract test on the chip first (the run stops if it fails), the simulator tier, the chip tier, the speed
# measurements with tools/bench (the default step, the fused step, each of the three fused speed settings alone,
# the two matrix-engine settings on the scenes with islands off), path tracer timing and images, and last the
# MuJoCo CPU baseline on an idle host. Everything goes into one results folder with a summary.md that is
# rewritten after every step.
#
# Where to run it: on a Trainium instance started from the AWS Neuron Deep Learning AMI, so the Neuron driver
# and runtime are present. Starting the instance is a maintainer's approved action and costs money while it
# runs. Stop the instance as soon as the script ends and the results folder is copied off it.
#
# Usage:
#   bash tools/release_run/chip_day.sh [--results DIR] [--python PY] [--jobs N] [--only a,b] [--skip a,b]
#                                      [--from NAME] [--quick]
#
# Options:
#   --results DIR   results folder; must be new or empty (default: $HOME/neuron_sim-release-runs/<UTC stamp>-chip)
#   --python PY     Python 3.12 or newer that creates the virtual environment (default: python3.12)
#   --jobs N        pytest-xdist workers for the simulator tier (default: auto); the chip tier is always serial
#   --only a,b      run only these steps
#   --skip a,b      leave these steps out (for example --skip simulator when the CPU run covered it)
#   --from NAME     start at step NAME; every later step runs too
#   --quick         measure speed at one environment count (BENCH_NENV=1024)
#   -h, --help      print this text and exit
#
# Environment (default after the name):
#   CORES                    8                    NeuronCores the speed measurements use
#   NEURON_RT_VISIBLE_CORES  0-(CORES-1)          NeuronCores the runtime may use
#   NEURON_LOGICAL_NC_CONFIG always 1             set by the script: the kernels are built for one physical core
#                                                 each, so one Trainium2 chip has 8 cores (trn2.3xlarge too)
#   NEURON_SIM_COMMIT        empty                commit recorded in run.env when the tree has no .git
#                                                 (a `git archive` copy)
#   NEURON_PINS              empty                exact toolchain pins added to the install line,
#                                                 for example "nki==X neuronx-cc==Y nrtpy==Z"
#   G2_NODE                  G2_DEFAULT below     node id of the first G=2 test
#   SIM_TIMEOUT              3600                 seconds one simulator test may take
#   CHIP_TIMEOUT             7200                 seconds one chip test may take
#   BENCH_NENV               128,1024,4096,8192   environment counts of the speed measurements (--quick: 1024)
#   BENCH_WARMUP             5                    warm-up seconds of each measurement
#   BENCH_RECORD             5                    recorded seconds of each measurement
#   BENCH_CHECK              50                   steps compared with MuJoCo after each measurement
#   PRICE_PER_HOUR           empty                instance price in USD per hour; adds cost columns to the reports
#   PT_SPP                   1,4,16               samples per pixel of the path tracer timing
#   PT_NENV                  1,8                  environment counts of the path tracer timing
#   IDLE_MAX_S               900                  most seconds to wait for an idle host before the baseline
#   IDLE_LOAD                1.0                  1-minute load average below which the host counts as idle
#
# Steps, in order (stop: a failure ends the run; continue: the run goes on):
#   preflight         stop      Python 3.12+, /dev/neuron0, neuron-ls.txt, free disk space
#   install           stop      fresh venv, pip install ".[test,mesh,trn]", toolchain.json, trainium must be ready
#   static            continue  tools/check_package.py --strict and tools/build_manifest.py --check
#   first-g2          stop      the G=2 test on the chip; a failure or a skip ends the run
#   simulator         continue  the simulator tier, junit/simulator.xml
#   triage-simulator  continue  triage-simulator.md
#   chip              continue  the chip tier through tools/release_run/chip_suite.py, chip/journals/
#   triage-chip       continue  triage-chip.md, with the crashed shards
#   bench-default     continue  bench/default.json: the step without the fused program, for reference
#   bench-fused       continue  bench/fused.json: the fused step, the base of the speed settings
#   bench-g2          continue  bench/fused-g2.json: two environments per partition
#   bench-exit        continue  bench/fused-exit.json: convergence exit, on humanoid_fall and boxstack
#   bench-balance     continue  bench/fused-balance.json: copies balanced across engines
#   bench-dense       continue  bench/fused-dense.json: dense inertia, scenes with islands off
#   bench-matrix      continue  bench/fused-matrix.json: matrix-engine Hessian, scenes with islands off
#   pathtrace-timing  continue  pathtrace/trainium.json and pathtrace/cpu.json, with images
#   pathtrace-images  continue  the two path tracer examples on the chip, to look at by eye
#   baseline          continue  waits for an idle host, then bench/cpu.json: MuJoCo on every CPU of the host
#   bench-table       continue  bench/table.md and bench/table.json
#   confirm           continue  confirm-status.md and .json
#
# Resume: a results folder is never reused, so a resumed run writes a new one. Activate the virtual environment
# of the earlier run first, then start at the step that failed:
#   . <earlier results>/venv/bin/activate
#   bash tools/release_run/chip_day.sh --from simulator
# The triage-simulator, triage-chip, bench-table and confirm steps read only the new folder, so --from cannot redo
# them for an earlier run. Run triage.py, bench_table.py or confirm.py on the earlier folder by hand instead
# (docs/chip-day.md, "How to resume").
#
# Exit status: 0 when every step that ran passed, 1 when a step failed, 2 for a bad option.
# The runbook is docs/chip-day.md.

set -uo pipefail

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)/lib.sh"

NEURON_INDEX=https://pip.repos.neuron.amazonaws.com
PLUGINS=("pytest-xdist>=3.5" "pytest-timeout>=2.3")
# Options of every pytest run: short tracebacks and xunit1 JUnit files are what triage.py reads best.
PYTEST_COMMON=(-ra --tb=short -p no:cacheprovider -o junit_family=xunit1)
SIM_MARKERS='(simulator or compiled) and not chip'
# Every packed chip test reads its outputs through tests/support/kernel_contract_checks.py like this one does.
G2_DEFAULT='tests/chip/contact/test_convex_mesh_pairs.py::test_asset_fields[narrowphase_plane_convex-convex-256-2]'
# The scenes that turn islands off; the two matrix-engine settings are dropped when islands are on.
ISLANDS_OFF=humanoid_training,humanoid_fall,boxstack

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

QUICK=0
rr_parse_common "$@"
if ((RR_HELP)); then
    usage
    exit 0
fi
for argument in ${RR_ARGS[@]+"${RR_ARGS[@]}"}; do
    case $argument in
        --quick) QUICK=1 ;;
        *)
            echo "error: unknown option '$argument' (see bash tools/release_run/chip_day.sh --help)" >&2
            exit 2
            ;;
    esac
done

CORES=${CORES:-8}
if [[ ! $CORES =~ ^[1-9][0-9]*$ ]]; then
    echo "error: CORES must be a positive whole number, not '$CORES'" >&2
    exit 2
fi
export NEURON_RT_VISIBLE_CORES=${NEURON_RT_VISIBLE_CORES:-0-$((CORES - 1))}
# neuron_sim compiles every kernel with logical core config 1 (neuron_sim/runtime/conv.py) and counts 8 cores per
# chip from it. The runtime's own default on trn2 is 2 (4 cores per chip), so a value of 2 inherited from the shell
# would leave cores 4-7 missing on a trn2.3xlarge and fail every --cores 8 measurement.
export NEURON_LOGICAL_NC_CONFIG=1
# The Neuron AMI keeps neuron-ls and the runtime library under /opt/aws/neuron; a non-login shell (ssh host cmd)
# may not have them on its paths.
if [[ -d /opt/aws/neuron/bin && ":$PATH:" != *":/opt/aws/neuron/bin:"* ]]; then
    export PATH="$PATH:/opt/aws/neuron/bin"
fi
if [[ -d /opt/aws/neuron/lib && ":${LD_LIBRARY_PATH:-}:" != *":/opt/aws/neuron/lib:"* ]]; then
    export LD_LIBRARY_PATH="/opt/aws/neuron/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
NEURON_PINS=${NEURON_PINS:-}
read -r -a PINS <<<"$NEURON_PINS"
G2_NODE=${G2_NODE:-$G2_DEFAULT}
SIM_TIMEOUT=${SIM_TIMEOUT:-3600}
CHIP_TIMEOUT=${CHIP_TIMEOUT:-7200}
BENCH_NENV=${BENCH_NENV:-128,1024,4096,8192}
((QUICK)) && BENCH_NENV=1024
BENCH_WARMUP=${BENCH_WARMUP:-5}
BENCH_RECORD=${BENCH_RECORD:-5}
BENCH_CHECK=${BENCH_CHECK:-50}
PRICE_PER_HOUR=${PRICE_PER_HOUR:-}
PT_SPP=${PT_SPP:-1,4,16}
PT_NENV=${PT_NENV:-1,8}
IDLE_MAX_S=${IDLE_MAX_S:-900}
IDLE_LOAD=${IDLE_LOAD:-1.0}

# Timing options shared by tools.bench.bench and tools.bench.mujoco_baseline.
BENCH_TIMING=(--warmup-s "$BENCH_WARMUP" --record-s "$BENCH_RECORD")
BENCH_PRICE=()
[[ -n $PRICE_PER_HOUR ]] && BENCH_PRICE=(--price-per-hour "$PRICE_PER_HOUR")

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
    if [[ -e /dev/neuron0 ]]; then
        echo "device: /dev/neuron0 found"
    else
        echo "error: /dev/neuron0 not found; run on a Trainium instance with the Neuron driver loaded"
        status=1
    fi
    if command -v neuron-ls >/dev/null 2>&1; then
        neuron-ls >"$RR_RESULTS/neuron-ls.txt" 2>&1 || echo "warning: neuron-ls failed; see neuron-ls.txt"
        cat "$RR_RESULTS/neuron-ls.txt"
    else
        echo "neuron-ls: not found; neuron-ls.txt not written"
    fi
    # nrtpy from pip loads the system libnrt.so.1: a runtime older than the nrtpy pip picks needs NEURON_PINS.
    if command -v dpkg-query >/dev/null 2>&1; then
        echo "Neuron system packages:"
        dpkg-query -W -f '  ${Package} ${Version}\n' 'aws-neuronx-*' 2>/dev/null || echo "  none found by dpkg-query"
    fi
    echo "free disk space where the results go:"
    df -h "$RR_RESULTS" || true
    echo "commit: $RR_COMMIT (tree dirty: $RR_DIRTY)"
    echo "results: $RR_RESULTS"
    echo "cores: $CORES; NEURON_RT_VISIBLE_CORES=$NEURON_RT_VISIBLE_CORES;" \
        "NEURON_LOGICAL_NC_CONFIG=$NEURON_LOGICAL_NC_CONFIG; pins: ${NEURON_PINS:-none}"
    echo "first G=2 test: $G2_NODE"
    echo "timeouts: simulator ${SIM_TIMEOUT} s, chip ${CHIP_TIMEOUT} s; jobs: $JOBS"
    echo "bench: nenv $BENCH_NENV, warm-up ${BENCH_WARMUP} s, record ${BENCH_RECORD} s, check $BENCH_CHECK steps," \
        "price per hour ${PRICE_PER_HOUR:-not set}"
    echo "path tracer: spp $PT_SPP, nenv $PT_NENV; idle wait: up to ${IDLE_MAX_S} s for load below $IDLE_LOAD"
    return "$status"
}

install_packages() {
    rr_venv "$RR_RESULTS/venv" || return 1
    run python -m pip install "$RR_ROOT[test,mesh,trn]" "${PLUGINS[@]}" ${PINS[@]+"${PINS[@]}"} \
        --extra-index-url "$NEURON_INDEX" || return 1
    python -m pip freeze >"$RR_RESULTS/pip-freeze.txt" || return 1
    echo "wrote $RR_RESULTS/pip-freeze.txt"
    local status=0
    run python -m neuron_sim.ops.toolchain --json >"$RR_RESULTS/toolchain.json" || status=1
    echo "wrote $RR_RESULTS/toolchain.json"
    run python -m neuron_sim.ops.toolchain --require trainium || status=1
    return "$status"
}

static_checks() {
    local status=0
    run "$(rr_python)" -B tools/check_package.py --strict || status=1
    run "$(rr_python)" -B tools/build_manifest.py --check || status=1
    return "$status"
}

# One G=2 packed kernel-contract test on the chip before anything else runs there. It must pass: a skip fails too.
first_g2() {
    local status=0
    run python -m pytest --chip "$G2_NODE" "${PYTEST_COMMON[@]}" --junitxml="$RR_RESULTS/junit/first-g2.xml" \
        --timeout "$CHIP_TIMEOUT" --timeout-method=thread || status=1
    run "$(rr_python)" -B tools/release_run/triage.py "$RR_RESULTS/junit/first-g2.xml" --require-pass \
        --title "first G=2 test" --output "$RR_RESULTS/triage-first-g2.md" \
        --json "$RR_RESULTS/triage-first-g2.json" --failed-list "$RR_RESULTS/failed-first-g2.txt" || status=1
    return "$status"
}

simulator_tier() {
    run python -m pytest tests -m "$SIM_MARKERS" "${PYTEST_COMMON[@]}" \
        --junitxml="$RR_RESULTS/junit/simulator.xml" -n "$JOBS" --timeout "$SIM_TIMEOUT"
}

triage_simulator() {
    run "$(rr_python)" -B tools/release_run/triage.py "$RR_RESULTS/junit/simulator.xml" --title "simulator tier" \
        --output "$RR_RESULTS/triage-simulator.md" --json "$RR_RESULTS/triage-simulator.json" \
        --failed-list "$RR_RESULTS/failed-simulator.txt"
}

# The chip tier, serial, one child per shard; journals and one JUnit file per shard in chip/journals.
chip_tier() {
    run python -m tools.release_run.chip_suite --journals "$RR_RESULTS/chip/journals" -- "${PYTEST_COMMON[@]}" \
        --timeout "$CHIP_TIMEOUT" --timeout-method=thread
}

triage_chip() {
    run "$(rr_python)" -B tools/release_run/triage.py "$RR_RESULTS/chip/journals" \
        --chip-journals "$RR_RESULTS/chip/journals" --title "chip tier" --output "$RR_RESULTS/triage-chip.md" \
        --json "$RR_RESULTS/triage-chip.json" --failed-list "$RR_RESULTS/failed-chip.txt"
}

# True when the chip tier left something to triage: a JUnit file, or the .exit file of a shard that ended without
# one (a crash or a timeout); triage.py then still reports the crashed shards and their tests to rerun.
chip_junit_exists() {
    compgen -G "$RR_RESULTS/chip/journals/*.xml" >/dev/null || compgen -G "$RR_RESULTS/chip/journals/*.exit" >/dev/null
}

# tools.bench.bench on the chip with the shared options; the step adds --nenv, the speed settings and --output.
# The report it wrote goes into the note of the step's row.
bench_run() {
    local status=0 output='' previous='' argument
    run python -m tools.bench.bench --device trainium --cores "$CORES" "${BENCH_TIMING[@]}" \
        --check-steps "$BENCH_CHECK" ${BENCH_PRICE[@]+"${BENCH_PRICE[@]}"} "$@" || status=$?
    for argument in "$@"; do
        [[ $previous == --output ]] && output=$argument
        previous=$argument
    done
    if [[ -n $output && -f $output ]]; then
        rr_note "wrote ${output#"$RR_RESULTS"/}"
    fi
    return "$status"
}

pathtrace_timing_runs() {
    local status=0
    run python -m tools.release_run.pathtrace_timing --device trainium --resident both --spp "$PT_SPP" \
        --nenv "$PT_NENV" --images "$RR_RESULTS/pathtrace/images-trainium" \
        --output "$RR_RESULTS/pathtrace/trainium.json" || status=1
    run python -m tools.release_run.pathtrace_timing --device cpu --resident off --spp 1,4 --nenv 1 \
        --images "$RR_RESULTS/pathtrace/images-cpu" --output "$RR_RESULTS/pathtrace/cpu.json" || status=1
    return "$status"
}

pathtrace_examples() {
    local status=0
    run python examples/render/pathtrace_room.py --device trainium --resident --spp 16 --bounces 4 \
        --out "$RR_RESULTS/pathtrace/room-trainium" || status=1
    run python examples/render/pathtrace_materials.py --device trainium --resident --spp 16 --bounces 4 --denoise \
        --out "$RR_RESULTS/pathtrace/materials-trainium" || status=1
    return "$status"
}

# The MuJoCo CPU baseline uses every CPU of the host, so it runs last, after the device steps, on an idle host.
baseline_run() {
    rr_wait_idle "$IDLE_MAX_S" "$IDLE_LOAD"
    run python -m tools.bench.mujoco_baseline --nenv "$BENCH_NENV" "${BENCH_TIMING[@]}" \
        ${BENCH_PRICE[@]+"${BENCH_PRICE[@]}"} --output "$RR_RESULTS/bench/cpu.json"
}

bench_table() {
    local bench="$RR_RESULTS/bench"
    run "$(rr_python)" -B tools/release_run/bench_table.py --baseline "$bench/cpu.json" "$bench/default.json" \
        "$bench/fused.json" "$bench/fused-g2.json" "$bench/fused-exit.json" "$bench/fused-balance.json" \
        "$bench/fused-dense.json" "$bench/fused-matrix.json" --output "$bench/table.md" --json "$bench/table.json"
}

# --- the run ---------------------------------------------------------------------------------------------------

rr_init chip
mkdir -p "$RR_RESULTS/chip" "$RR_RESULTS/bench" "$RR_RESULTS/pathtrace"

rr_step preflight stop preflight
rr_step install stop install_packages
rr_step static continue static_checks
rr_step first-g2 stop first_g2
rr_step simulator continue simulator_tier
if [[ -f $RR_RESULTS/junit/simulator.xml ]]; then
    rr_step triage-simulator continue triage_simulator
else
    rr_skip triage-simulator "no junit/simulator.xml"
fi
rr_step chip continue chip_tier
if chip_junit_exists; then
    rr_step triage-chip continue triage_chip
else
    rr_skip triage-chip "no JUnit or .exit file in chip/journals"
fi
rr_step bench-default continue bench_run --nenv 128,1024 --output "$RR_RESULTS/bench/default.json"
rr_step bench-fused continue bench_run --nenv "$BENCH_NENV" --fused --output "$RR_RESULTS/bench/fused.json"
rr_step bench-g2 continue bench_run --nenv "$BENCH_NENV" --fused --envs-per-partition 2 \
    --output "$RR_RESULTS/bench/fused-g2.json"
rr_step bench-exit continue bench_run --nenv "$BENCH_NENV" --fused --convergence-exit \
    --scenes humanoid_fall,boxstack --output "$RR_RESULTS/bench/fused-exit.json"
rr_step bench-balance continue bench_run --nenv "$BENCH_NENV" --fused --balance-engines \
    --output "$RR_RESULTS/bench/fused-balance.json"
rr_step bench-dense continue bench_run --nenv "$BENCH_NENV" --fused --dense-inertia --scenes "$ISLANDS_OFF" \
    --output "$RR_RESULTS/bench/fused-dense.json"
rr_step bench-matrix continue bench_run --nenv "$BENCH_NENV" --fused --matrix-engine-hessian \
    --scenes "$ISLANDS_OFF" --output "$RR_RESULTS/bench/fused-matrix.json"
rr_step pathtrace-timing continue pathtrace_timing_runs
rr_step pathtrace-images continue pathtrace_examples
rr_step baseline continue baseline_run
rr_step bench-table continue bench_table
rr_step confirm continue run "$(rr_python)" -B tools/release_run/confirm.py status \
    --junit "$RR_RESULTS/junit" "$RR_RESULTS/chip/journals" \
    --output "$RR_RESULTS/confirm-status.md" --json "$RR_RESULTS/confirm-status.json"

rr_finish
exit "$RR_STATUS"
