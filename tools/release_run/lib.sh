# shellcheck shell=bash
# Step runner shared by tools/release_run/cpu_full.sh and tools/release_run/chip_day.sh.
#
# Source it from a script (Bash 4 or newer). Use `set -uo pipefail` in the script, never `set -e`: the library
# handles the status of every step itself, and rr_step returns the status of a failed `continue` step.
#
#     set -uo pipefail
#     . "$(dirname "$0")/lib.sh"
#     rr_parse_common "$@"                  # common options; everything else is left in RR_ARGS
#     # ... handle RR_HELP and RR_ARGS here, before rr_init ...
#     rr_init cpu                           # results folder, run.env, steps.tsv
#     rr_step preflight stop my_preflight   # a shell function or any command, run from the repository root
#     rr_step cpu continue python -m pytest ...
#     rr_finish
#     exit "$RR_STATUS"
#
# Functions:
#   rr_parse_common "$@"   Parse --results DIR, --only a,b, --skip a,b, --from NAME, --python PY, --jobs N and
#                          -h/--help (also in the --name=value form). Unknown arguments are kept, in order, in the
#                          array RR_ARGS; everything from a `--` on is kept there untouched, the `--` included.
#   rr_init KIND           Set RR_ROOT and RR_KIND, create the results folder RR_RESULTS (default
#                          $HOME/neuron_sim-release-runs/<UTC stamp>-KIND; a folder that is not empty is refused
#                          with exit 2), create logs/ and junit/, write run.env and the steps.tsv header. Sets
#                          RR_COMMIT (from git; in a tree without .git, such as a `git archive` copy, from
#                          $NEURON_SIM_COMMIT, else unknown) and RR_DIRTY (1, 0 or unknown).
#   rr_selected NAME       True when step NAME runs: listed in --only (when given), not listed in --skip, and at
#                          or after the step named by --from.
#   rr_step NAME POLICY CMD...
#                          POLICY is stop or continue. Run CMD from RR_ROOT, with its output shown and appended to
#                          logs/NN-NAME.log, add a row to steps.tsv and rewrite the summary. A failed stop step
#                          finishes the summary and exits 1. Otherwise return the status of CMD (0 when the step
#                          is not selected; it gets a skipped row).
#   rr_skip NAME REASON    Add a skipped row for NAME with REASON in its note.
#   rr_note TEXT           Add TEXT to the note of the last row. Inside a running step it goes to that step's row.
#   rr_venv DIR            Create a virtual environment with $PYTHON, put it first on PATH, upgrade pip quietly.
#                          Called inside a step, it also takes effect for every later step.
#   rr_wait_idle MAX_S THRESHOLD
#                          Wait until the 1-minute load average is below THRESHOLD or MAX_S seconds passed; print
#                          the load every 30 s; record load_before_baseline in run.env; always return 0.
#   rr_python              Print the Python that runs the tools of tools/release_run: the active virtual
#                          environment's python when there is one, else $PYTHON (checked by preflight to be 3.12 or
#                          newer), else python3. Call it when a step starts, so that a venv made by install counts.
#   rr_summary             Write summary.md and summary.json with summary.py, run by rr_python. A failure is
#                          printed, never fatal.
#   rr_finish              Record finished_utc, write the summary, print its path, and set RR_STATUS: 0 when every
#                          step that ran passed, else 1 (also 1 when --from named no step).
#
# Variables: RR_ROOT, RR_RESULTS, RR_KIND, RR_COMMIT, RR_DIRTY, RR_ONLY, RR_SKIP, RR_FROM, RR_ARGS, RR_HELP,
# RR_STATUS, and PYTHON (default python3.12) and JOBS (default auto), both read from the environment when set.
#
# Results folder: run.env (key=value lines; when a key appears twice the last line wins), steps.tsv (tab
# separated, header row first), logs/NN-<step>.log, junit/, and whatever the steps write.
# Every step reads standard input from /dev/null, so a prompt can never stop an unattended run.

if [[ -z ${BASH_VERSINFO+x} ]] || ((BASH_VERSINFO[0] < 4)); then
    echo "error: tools/release_run/lib.sh needs Bash 4 or newer" >&2
    return 2 2>/dev/null || exit 2
fi

_RR_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
_RR_HEADER=$'index\tname\tpolicy\tstatus\texit\tstart_utc\tseconds\tlog\tnote'
_RR_INDEX=0
_RR_FROM_REACHED=0
_RR_READY=0
_RR_CURRENT=''

RR_ROOT="$(cd "$_RR_LIB_DIR/../.." && pwd -P)"
RR_RESULTS=''
RR_KIND=''
RR_COMMIT=unknown
RR_DIRTY=unknown
RR_ONLY=''
RR_SKIP=''
RR_FROM=''
RR_ARGS=()
RR_HELP=0
RR_STATUS=0
PYTHON="${PYTHON:-python3.12}"
JOBS="${JOBS:-auto}"

# --- helpers (private) -----------------------------------------------------------------------------------------

_rr_die() {
    echo "error: $*" >&2
    exit 2
}

# Print the text with tabs, carriage returns and newlines turned into spaces, so it fits in one TSV cell.
_rr_clean() {
    local text=$1
    text=${text//$'\t'/ }
    text=${text//$'\r'/ }
    text=${text//$'\n'/ }
    printf '%s' "$text"
}

_rr_utc() {
    date -u +%Y-%m-%dT%H:%M:%SZ
}

_rr_require_init() {
    ((_RR_READY == 1)) || _rr_die "$1 called before rr_init"
}

_rr_check_name() {
    [[ $1 =~ ^[A-Za-z0-9._-]+$ ]] || _rr_die "bad step name '$1' (letters, digits, '.', '_' and '-' only)"
}

# True when NAME is one of the comma separated LIST.
_rr_in_list() {
    [[ ",$2," == *",$1,"* ]]
}

# Append KEY=VALUE to run.env.
_rr_env_set() {
    [[ -n $RR_RESULTS && -f $RR_RESULTS/run.env ]] || return 0
    printf '%s=%s\n' "$1" "$(_rr_clean "$2")" >>"$RR_RESULTS/run.env"
}

# Append one row to steps.tsv: index name policy status exit start_utc seconds log note.
_rr_row() {
    local cells=() cell
    for cell in "$@"; do
        cells+=("$(_rr_clean "$cell")")
    done
    local IFS=$'\t'
    printf '%s\n' "${cells[*]}" >>"$RR_RESULTS/steps.tsv"
}

_rr_set_option() {
    local option=$1 value=$2
    case $option in
        --results)
            [[ -n $value ]] || _rr_die "--results needs a folder"
            RR_RESULTS=$value
            ;;
        --only) RR_ONLY=${value// /} ;;
        --skip) RR_SKIP=${value// /} ;;
        --from) RR_FROM=$value ;;
        --python)
            [[ -n $value ]] || _rr_die "--python needs an interpreter"
            PYTHON=$value
            ;;
        --jobs)
            [[ -n $value ]] || _rr_die "--jobs needs a number or auto"
            JOBS=$value
            ;;
    esac
}

_rr_activate() {
    export VIRTUAL_ENV=$1
    export PATH="$1/bin:$PATH"
    unset PYTHONHOME
    hash -r
}

# A step that ran rr_venv did so in a subshell; take the environment it recorded in run.env over to this shell.
_rr_sync_venv() {
    local dir
    dir=$(sed -n 's/^venv=//p' "$RR_RESULTS/run.env" 2>/dev/null | tail -n 1)
    if [[ -n $dir && -d $dir/bin && ${VIRTUAL_ENV:-} != "$dir" ]]; then
        _rr_activate "$dir"
    fi
}

# Print the notes that rr_note collected while step NN ran, joined with "; ", and forget them.
_rr_take_notes() {
    local file="$RR_RESULTS/.notes-$1" line joined=''
    [[ -f $file ]] || return 0
    while IFS= read -r line || [[ -n $line ]]; do
        [[ -n $line ]] || continue
        joined=${joined:+$joined; }$line
    done <"$file"
    rm -f "$file"
    printf '%s' "$joined"
}

# --- public functions ------------------------------------------------------------------------------------------

rr_parse_common() {
    RR_ARGS=()
    while (($# > 0)); do
        case $1 in
            --results | --only | --skip | --from | --python | --jobs)
                (($# >= 2)) || _rr_die "$1 needs a value"
                _rr_set_option "$1" "$2"
                shift 2
                ;;
            --results=* | --only=* | --skip=* | --from=* | --python=* | --jobs=*)
                _rr_set_option "${1%%=*}" "${1#*=}"
                shift
                ;;
            -h | --help)
                RR_HELP=1
                shift
                ;;
            --)
                RR_ARGS+=("$@")
                break
                ;;
            *)
                RR_ARGS+=("$1")
                shift
                ;;
        esac
    done
    export PYTHON JOBS
}

rr_init() {
    (($# == 1)) || _rr_die "rr_init needs one kind, such as cpu or chip"
    [[ $1 =~ ^[A-Za-z0-9._-]+$ ]] || _rr_die "bad kind '$1'"
    RR_KIND=$1
    RR_ROOT="$(cd "$_RR_LIB_DIR/../.." && pwd -P)"
    if [[ -z $RR_RESULTS ]]; then
        [[ -n ${HOME:-} ]] || _rr_die "HOME is not set; pass --results DIR"
        RR_RESULTS="$HOME/neuron_sim-release-runs/$(date -u +%Y%m%dT%H%M%SZ)-$RR_KIND"
    fi
    if [[ -e $RR_RESULTS && ! -d $RR_RESULTS ]]; then
        _rr_die "results path exists and is not a folder: $RR_RESULTS"
    fi
    if [[ -d $RR_RESULTS && -n "$(ls -A "$RR_RESULTS" 2>/dev/null)" ]]; then
        _rr_die "results folder is not empty: $RR_RESULTS (pass --results with a new or empty folder)"
    fi

    # Read the state of the tree before the results folder exists, in case it lies inside the tree.
    # A tree unpacked from `git archive` has no .git: then the commit comes from $NEURON_SIM_COMMIT when set.
    local commit dirty porcelain version
    commit=$(git -C "$RR_ROOT" rev-parse HEAD 2>/dev/null) || commit=''
    [[ -n $commit ]] || commit=${NEURON_SIM_COMMIT:-unknown}
    if porcelain=$(git -C "$RR_ROOT" status --porcelain 2>/dev/null); then
        if [[ -n $porcelain ]]; then dirty=1; else dirty=0; fi
    else
        dirty=unknown
    fi
    RR_COMMIT=$commit
    RR_DIRTY=$dirty
    version=missing
    if command -v "$PYTHON" >/dev/null 2>&1; then
        version=$("$PYTHON" -c 'import platform; print(platform.python_version())' 2>/dev/null) || version=missing
        [[ -n $version ]] || version=missing
    fi

    mkdir -p "$RR_RESULTS/logs" "$RR_RESULTS/junit" || _rr_die "cannot create the results folder $RR_RESULTS"
    RR_RESULTS="$(cd "$RR_RESULTS" && pwd -P)"
    : >"$RR_RESULTS/run.env"
    _rr_env_set kind "$RR_KIND"
    _rr_env_set root "$RR_ROOT"
    _rr_env_set commit "$commit"
    _rr_env_set dirty "$dirty"
    _rr_env_set started_utc "$(_rr_utc)"
    _rr_env_set host "$(uname -n 2>/dev/null || echo unknown)"
    _rr_env_set python "$version"
    printf '%s\n' "$_RR_HEADER" >"$RR_RESULTS/steps.tsv"

    _RR_INDEX=0
    _RR_FROM_REACHED=0
    _RR_READY=1
    RR_STATUS=0
    export RR_ROOT RR_RESULTS RR_KIND PYTHON JOBS
    echo "results: $RR_RESULTS"
}

rr_selected() {
    local name=$1
    if [[ -n $RR_FROM ]] && ((_RR_FROM_REACHED == 0)); then
        [[ $name == "$RR_FROM" ]] || return 1
        _RR_FROM_REACHED=1
    fi
    if [[ -n $RR_ONLY ]] && ! _rr_in_list "$name" "$RR_ONLY"; then
        return 1
    fi
    if [[ -n $RR_SKIP ]] && _rr_in_list "$name" "$RR_SKIP"; then
        return 1
    fi
    return 0
}

rr_step() {
    _rr_require_init rr_step
    (($# >= 3)) || _rr_die "rr_step needs NAME POLICY COMMAND..."
    local name=$1 policy=$2
    shift 2
    _rr_check_name "$name"
    case $policy in
        stop | continue) ;;
        *) _rr_die "rr_step $name: policy must be stop or continue, not '$policy'" ;;
    esac

    _RR_INDEX=$((_RR_INDEX + 1))
    local nn
    printf -v nn '%02d' "$_RR_INDEX"
    if ! rr_selected "$name"; then
        echo "-- [$nn] $name: not selected"
        _rr_row "$nn" "$name" "$policy" skipped - - - - 'not selected'
        rr_summary
        return 0
    fi

    local log="logs/$nn-$name.log" start t0 status seconds result note
    start=$(_rr_utc)
    t0=$SECONDS
    rm -f "$RR_RESULTS/.notes-$nn"
    echo "== [$nn] $name ($policy) started $start" | tee -a "$RR_RESULTS/$log"
    _RR_CURRENT=$nn
    (cd "$RR_ROOT" && "$@") </dev/null 2>&1 | tee -a "$RR_RESULTS/$log"
    status=${PIPESTATUS[0]}
    _RR_CURRENT=''
    seconds=$((SECONDS - t0))
    _rr_sync_venv
    if ((status == 0)); then result=passed; else result=failed; fi
    echo "== [$nn] $name $result (exit $status, ${seconds} s)" | tee -a "$RR_RESULTS/$log"
    note=$(_rr_take_notes "$nn")
    _rr_row "$nn" "$name" "$policy" "$result" "$status" "$start" "$seconds" "$log" "$note"
    rr_summary

    if ((status != 0)) && [[ $policy == stop ]]; then
        echo "stopped: step $name failed (exit $status); see $RR_RESULTS/$log" >&2
        rr_finish
        exit 1
    fi
    return "$status"
}

rr_skip() {
    _rr_require_init rr_skip
    (($# >= 1)) || _rr_die "rr_skip needs NAME REASON"
    local name=$1 reason=${2:-skipped}
    _rr_check_name "$name"
    _RR_INDEX=$((_RR_INDEX + 1))
    local nn
    printf -v nn '%02d' "$_RR_INDEX"
    rr_selected "$name" || true    # called for --from only: a skipped step can still be where the run resumes
    echo "-- [$nn] $name skipped: $reason"
    _rr_row "$nn" "$name" - skipped - - - - "$reason"
    rr_summary
    return 0
}

rr_note() {
    _rr_require_init rr_note
    local text
    text=$(_rr_clean "$*")
    [[ -n $text ]] || return 0
    if [[ -n $_RR_CURRENT ]]; then
        # Inside a running step: its row is written when the step ends.
        printf '%s\n' "$text" >>"$RR_RESULTS/.notes-$_RR_CURRENT"
        return 0
    fi
    local file="$RR_RESULTS/steps.tsv" tmp="$RR_RESULTS/.steps.tsv.tmp" rows
    rows=$(wc -l <"$file")
    if ((rows < 2)); then
        echo "warning: rr_note before any step; note dropped: $text" >&2
        return 0
    fi
    RR_NOTE_TEXT=$text awk -F '\t' -v OFS='\t' -v last="$rows" '
        NR == last { $9 = ($9 == "" || $9 == "-") ? ENVIRON["RR_NOTE_TEXT"] : $9 "; " ENVIRON["RR_NOTE_TEXT"] }
        { print }' "$file" >"$tmp" && mv "$tmp" "$file"
    rr_summary
}

rr_venv() {
    (($# == 1)) || _rr_die "rr_venv needs one folder"
    local dir=$1
    if ! "$PYTHON" -m venv "$dir"; then
        echo "error: '$PYTHON -m venv $dir' failed" >&2
        return 1
    fi
    dir=$(cd "$dir" && pwd -P) || return 1
    _rr_activate "$dir"
    _rr_env_set venv "$dir"
    if ! "$dir/bin/python" -m pip install --quiet --upgrade pip; then
        echo "warning: upgrading pip in $dir failed; going on with the pip the environment has" >&2
    fi
    return 0
}

rr_wait_idle() {
    local max_s=${1:-900} threshold=${2:-1.0} load='' waited=0 next_print=0
    if [[ ! $max_s =~ ^[0-9]+$ ]]; then
        echo "warning: rr_wait_idle: bad MAX_S '$max_s'; using 900" >&2
        max_s=900
    fi
    if [[ ! $threshold =~ ^[0-9]+([.][0-9]+)?$ ]]; then
        echo "warning: rr_wait_idle: bad THRESHOLD '$threshold'; using 1.0" >&2
        threshold=1.0
    fi
    if [[ ! -r /proc/loadavg ]]; then
        echo "load: /proc/loadavg is not readable; not waiting"
        _rr_env_set load_before_baseline unknown
        return 0
    fi
    while :; do
        read -r load _ </proc/loadavg
        if awk -v current="$load" -v limit="$threshold" 'BEGIN { exit !(current + 0 < limit + 0) }'; then
            break
        fi
        if ((waited >= max_s)); then
            echo "load: still $load after ${waited} s (threshold $threshold); going on"
            break
        fi
        if ((waited >= next_print)); then
            echo "load: $load; waiting until it is below $threshold (${waited} s of ${max_s} s)"
            next_print=$((next_print + 30))
        fi
        sleep 5
        waited=$((waited + 5))
    done
    echo "load before the baseline: $load"
    _rr_env_set load_before_baseline "$load"
    return 0
}

rr_python() {
    if [[ -n ${VIRTUAL_ENV:-} && -x $VIRTUAL_ENV/bin/python ]]; then
        printf '%s\n' "$VIRTUAL_ENV/bin/python"
    elif command -v "$PYTHON" >/dev/null 2>&1; then
        command -v "$PYTHON"
    else
        command -v python3 2>/dev/null || printf '%s\n' python3
    fi
}

rr_summary() {
    [[ -n $RR_RESULTS && -d $RR_RESULTS ]] || return 0
    local python
    python=$(rr_python)
    if ! command -v "$python" >/dev/null 2>&1; then
        echo "summary: no Python found (tried the virtual environment, $PYTHON and python3); no summary written" >&2
        return 0
    fi
    local status=0
    "$python" -B "$RR_ROOT/tools/release_run/summary.py" "$RR_RESULTS" || status=$?
    if ((status != 0)); then
        echo "summary: summary.py failed (exit $status); the run goes on" >&2
    fi
    return 0
}

rr_finish() {
    _rr_require_init rr_finish
    local unmatched=0
    if [[ -n $RR_FROM ]] && ((_RR_FROM_REACHED == 0)); then
        echo "warning: --from $RR_FROM matched no step, so no step ran" >&2
        unmatched=1
    fi
    _rr_env_set finished_utc "$(_rr_utc)"
    rr_summary
    RR_STATUS=0
    if awk -F '\t' 'NR > 1 && $4 == "failed" { found = 1 } END { exit !found }' "$RR_RESULTS/steps.tsv"; then
        RR_STATUS=1
    fi
    ((unmatched == 0)) || RR_STATUS=1
    echo "summary: $RR_RESULTS/summary.md"
    if ((RR_STATUS == 0)); then
        echo "result: every step that ran passed"
    else
        echo "result: failed (see steps.tsv and summary.md)"
    fi
    return 0
}
