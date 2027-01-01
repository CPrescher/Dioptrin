#!/bin/bash
# Dioptrin 0.22.0 paper rerun on the MacBook (M4 Pro, Metal).
# Protocol: docs/benchmarks/2026-12-30-paper-0.22.0/README.md
#
# Usage, from anywhere inside the checkout:
#   bash benchmarks/comparison/paper-0.22.0/run-macos.sh             # all passes
#   bash benchmarks/comparison/paper-0.22.0/run-macos.sh --quick     # quick check only
#   bash benchmarks/comparison/paper-0.22.0/run-macos.sh --dry-run   # print commands
#
# The passes run in order; each writes its own directory under
# benchmark-results/ and its own <name>.log. A pass whose result directory
# already exists is skipped (compare.py refuses to write into an existing
# directory), so after an interruption delete the unfinished pass's directory
# and start the script again. A failed pass does not stop the next one, but the
# script then exits with 1 and names the failed passes.
# Start and exit lines with time stamps go to the terminal and to
# benchmark-results/run-macos-0.22.0.log.
#
# The Mac measures the GPUs (Metal, and pyFAI with OpenCL) and the CPU at 1 and
# 8 workers for all three libraries. CPU scaling is measured on Maxwell. Stock
# pyfai-full is left out of the 2D CPU pass because of the uninitialised buffer
# in pyFAI 2026.9.0 (see the protocol).
# compare.py re-executes itself with -E -s, so calling the venv python without
# those flags (as here and in that run) gives the same interpreter flags as the
# Windows script.
set -u

quick=0
dry_run=0
for arg in "$@"; do
    case $arg in
        --quick) quick=1 ;;
        --dry-run) dry_run=1 ;;
        -h | --help)
            sed -n '2,8p' "$0"
            exit 0
            ;;
        *)
            echo "unknown argument: $arg (use --quick, --dry-run)" >&2
            exit 2
            ;;
    esac
done

cd "$(dirname "$0")/../../.." || exit 1
PY=.venv-benchmark/bin/python
CMP=benchmarks/comparison/compare.py
OUT=benchmark-results
RUNLOG=$OUT/run-macos-0.22.0.log
CPU="dioptrin-pixel_split dioptrin-pyfai_full"
LIBS="azint azint-cached pyfai-bbox"
METAL="pyfai-full-opencl dioptrin-pixel_split-metal dioptrin-pyfai_full-metal \
 dioptrin-pixel_split-metal-batch dioptrin-pyfai_full-metal-batch"
GPU="--opencl-device gpu --metal-device 0 --gpu-precision f32_compensated"
CAKES="--dioptrin-2d-path batch --dioptrin-2d-batch-split nested"

if [[ ! -x $PY ]]; then
    if [[ $dry_run == 1 ]]; then
        echo "note: $PY not found; printing the commands only" >&2
    else
        echo "error: $PY not found in $PWD." >&2
        echo "Build the environment first:" >&2
        echo "  python3 benchmarks/comparison/setup.py --with-metal --with-opencl --azint-fast-math" >&2
        exit 1
    fi
fi
[[ $dry_run == 1 ]] || mkdir -p "$OUT"

failed=()

log() {
    echo "$*"
    [[ $dry_run == 1 ]] || echo "$*" >> "$RUNLOG"
}

run() {
    local name=$1 code
    shift
    if [[ $dry_run == 1 ]]; then
        echo "$PY $CMP --output $OUT/$name $* > $OUT/$name.log 2>&1"
        return
    fi
    if [[ -e $OUT/$name ]]; then
        log "=== $name skipped: $OUT/$name already exists $(date)"
        return
    fi
    log "=== $name start $(date)"
    "$PY" "$CMP" --output "$OUT/$name" "$@" > "$OUT/$name.log" 2>&1
    code=$?
    log "=== $name exit $code $(date)"
    [[ $code == 0 ]] || failed+=("$name (exit $code)")
}

finish() {
    if [[ ${#failed[@]} -gt 0 ]]; then
        log "=== FAILED: $(printf '%s; ' "${failed[@]}")see the logs in $OUT"
        exit 1
    fi
    exit 0
}

# Word splitting of $CPU, $LIBS, $METAL, $GPU and $CAKES is intended below.
# shellcheck disable=SC2086
if [[ $quick == 1 ]]; then
    # Installation check (a few minutes): every variant of the passes below on
    # the small synthetic dataset at 1 and 2 workers. Stock pyfai-full runs in 1D only.
    run 2026-12-30-macos-quick-1d --suite quick --dimensions 1d $GPU --variants $CPU $LIBS pyfai-full $METAL
    run 2026-12-30-macos-quick-2d --suite quick --dimensions 2d $CAKES $GPU --variants $CPU $LIBS $METAL
    finish
fi

# shellcheck disable=SC2086
{
    # 1. Primary float64 GPU pass, 3 trials of 3 x 1 s blocks.
    run 2026-12-30-macos-gpu-f64 --dimensions 1d 2d --workers 1 --trials 3 --seconds 1.0 \
        $CAKES $GPU --variants $METAL
    # 2. Dioptrin CPU reference, same settings (compare.py adds 1 worker to the 8).
    run 2026-12-30-macos-cpu-reference --dimensions 1d 2d --workers 8 --trials 3 --seconds 1.0 \
        $CAKES --variants $CPU
    # 3. float32 inputs, GPU (suite defaults: 1 trial, 3 x 0.3 s).
    run 2026-12-30-macos-gpu-f32 --dimensions 1d 2d --workers 1 --input-dtype float32 \
        $CAKES $GPU --variants $METAL
    # 4. and 5. azint and pyFAI on the CPU, same settings as pass 2.
    run 2026-12-30-macos-cpu-libraries-1d --dimensions 1d --workers 8 --trials 3 --seconds 1.0 \
        --variants $LIBS pyfai-full
    run 2026-12-30-macos-cpu-libraries-2d --dimensions 2d --workers 8 --trials 3 --seconds 1.0 \
        --variants $LIBS
}
[[ $dry_run == 1 ]] || log "=== all done $(date)"
finish
